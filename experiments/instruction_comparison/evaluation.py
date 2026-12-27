"""Evaluate four fixed routes with generation, exact matching and request-level timings."""

import csv
import json
from pathlib import Path
import statistics
from tempfile import TemporaryDirectory
import time

import torch

from experiments.instruction_comparison.data import GROUPS, read_split, sha, write_json
from nanochat.checkpoint_manager import build_model
from nanochat.common import resolve_precision_policy
from nanochat.engine import Engine
from nanochat.reasoning.gpu_two_stage import InstructionRuntime
from nanochat.reasoning.instruction_normalization import frame


def training_stats(root, arm, final_step, records, journal):
    seen, execution_inputs = set(), set()
    exposures = executions = inputs = capacity = targets = 0
    seconds = 0.
    expected = 1
    for path in sorted((root/arm).glob("meta_*.json"), key=lambda p:int(p.stem[5:])):
        if int(path.stem[5:]) > final_step:
            continue
        data = json.loads(path.read_text())["instruction_comparison"]
        for update in data["updates"]:
            if update["step"] != expected:
                raise ValueError(f"Missing or overlapping update history for {arm} at step {expected}")
            expected += 1
            ids = update["source_ids"]
            seen.update(ids)
            exposures += len(ids)
            if update["samples"].get("execute",0):
                executions += update["samples"]["execute"]
                execution_inputs.update(records[i]["understanding"] for i in ids)
            inputs += update["input_tokens"]
            capacity += update["input_capacity"]
            targets += sum(update["target_tokens"].values())
            seconds += update["seconds"]
            journal.write(json.dumps(dict(arm=arm,**update),allow_nan=False)+"\n")
    if expected != final_step+1:
        raise ValueError(f"Incomplete training history for {arm}")
    return dict(arm=arm, sources=len(records), distinct_sources=len(seen), exposures=exposures,
                repeated_source_exposures=exposures-len(seen), execution_exposures=executions,
                repeated_execution_inputs=executions-len(execution_inputs), nonpadding_inputs=inputs,
                supervised_targets=targets, input_capacity=capacity, update_seconds=seconds)


def direct(engine, question, budget, chunk=None):
    tok = engine.tokenizer
    controls = {tok.encode_special(s) for s in tok.get_special_tokens()}
    tokens = []
    for step in engine.generate_steps(tok.render_next_turn(question), max_tokens=budget, temperature=0,
                                      enable_tools=False, prefill_chunk_size=chunk):
        reason, token = step.finish_reason[0], step.token_ids[0]
        if reason == "eos":
            try:
                content = b"".join(tok.decode_single_token_bytes(t) for t in tokens).decode("utf8")
                return dict(status="finished", content=content, execution_finish_reason=reason)
            except UnicodeDecodeError:
                reason = "invalid_utf8"
                break
        if token in controls:
            reason = "invalid_control"
            break
        tokens.append(token)
    return dict(status="failed", content="", execution_finish_reason=reason)


def checked(call):
    try:
        return call()
    except (ValueError, torch.OutOfMemoryError) as exc:
        return dict(status="failed", content="", error=str(exc))


def measure(call, device, repeats):
    timings = []
    for _ in range(repeats):
        cuda = device.type == "cuda"
        if cuda:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        marks = {}
        def mark(name):
            if name in ("understand_end", "execute_start"):
                marks[name] = time.perf_counter()
        cpu, wall = time.process_time(), time.perf_counter()
        if cuda:
            start.record()
        result = checked(lambda: call(mark))
        if cuda:
            end.record()
            end.synchronize()
        timings.append(dict(wall_ms=1000*(time.perf_counter()-wall), cpu_ms=1000*(time.process_time()-cpu),
                            gpu_ms=start.elapsed_time(end) if cuda else None,
                            switch_ms=1000*(marks["execute_start"]-marks["understand_end"]) if len(marks)==2 else None,
                            peak_bytes=torch.cuda.max_memory_allocated(device) if cuda else None,
                            status=result["status"]))
    return timings


def percentile(values, q):
    ordered = sorted(values)
    point = (len(ordered)-1)*q
    lo = int(point)
    return ordered[lo] + (point-lo)*(ordered[min(lo+1,len(ordered)-1)]-ordered[lo])


def answer_overlap(records, scores, train_answers):
    """Partition the original denominators by exact target string, preserving repeated rows."""
    seen = [score for row, score in zip(records, scores, strict=True) if row["answer"] in train_answers]
    return dict(seen_answer_n=len(seen), seen_answer_correct=sum(seen),
                unseen_answer_n=len(scores)-len(seen), unseen_answer_correct=sum(scores)-sum(seen))


def tokenizer_description(tok):
    cap = tok.get("requested_vocab_size")
    source = "沿用父模型词表" if cap is None else f"词表上限 {cap}"
    return (f"{source}，实际词表 {tok['actual_vocab_size']}。前置分词 {tok['pretokenizer'] or '关闭'}。"
            f"理解和执行的特殊 token ID 分别为 {tok['understand_token_id']} 和 {tok['execute_token_id']}。")


@torch.inference_mode()
def evaluate_arm(args, manifest, splits, arm, stream, train_answers):
    device = torch.device(args.device)
    chunk = getattr(args, "prefill_chunk_size", None)
    sampler = getattr(args, "ins_sampler", "eager")
    model,tok,meta = build_model(args.run/arm,args.steps,device,"eval",attention_backend="sdpa",
                                 precision_policy=resolve_precision_policy(device,manifest.get("compute_dtype","float32")))
    contract = meta["instruction_comparison"]["contract"]
    if (contract["manifest"] != sha((args.run/"manifest.json").read_bytes()) or contract["arm"] != arm
            or contract["steps"] != args.steps):
        raise ValueError("Evaluation requires the frozen experiment's final checkpoint")
    engine = Engine(model,tok)
    ref = InstructionRuntime(engine,"two-pass-reference")
    mode = "two-pass-gpu-resident" if device.type=="cuda" else "two-pass-reference"
    runtime = InstructionRuntime(engine,mode,sampler=sampler,prefill_chunk_size=chunk) if arm in ("B","C") else None
    result = []
    limits = dict(max_understanding_tokens=args.understanding_budget, max_execution_tokens=args.answer_budget)
    for route in (("direct",) if arm=="A" else ("two_stage",) if arm=="B" else ("direct","two_stage")):
        two = route=="two_stage"
        def predict(x, show=False, observe=None):
            if two:
                return runtime.generate(x, show_understanding=show, observe=observe, **limits)
            return direct(engine,x,args.answer_budget,chunk)
        checked(lambda: predict(next(iter(splits.values()))[0]["input"]))
        for group, records in splits.items():
            scores, meanings, oracles, times = [], [], [], []
            for idx,row in enumerate(records):
                actual = checked(lambda: predict(row["input"],show=two))
                correct = actual["status"]=="finished" and actual["content"]==row["answer"]
                scores.append(correct)
                oracle = None
                if two:
                    meanings.append(actual.get("understanding")==row["understanding"])
                    p,s = frame(tok,"execute")
                    def oracle_call():
                        ids,stop = ref._reference("execute",p+tok.encode(row["understanding"])+s,args.answer_budget,
                                                  lambda:None,None)
                        return dict(status=stop, content=tok.decode(ids))
                    oracle = checked(oracle_call)
                    oracles.append(oracle["status"]=="eos" and oracle["content"]==row["answer"])
                timing = measure(lambda observe: predict(row["input"],observe=observe),device,args.repeats)
                times.extend(timing)
                stream.write(json.dumps(dict(arm=arm, route=route, checkpoint=meta["checkpoint_id"], group=group,
                                             source_record=idx, annotation=row, actual=actual, correct=correct,
                                             answer_seen_in_train=row["answer"] in train_answers,
                                             oracle=oracle, timing=timing),ensure_ascii=False,allow_nan=False)+"\n")
            wall = [t["wall_ms"] for t in times]
            result.append(dict(group=group,arm=arm,route=route,checkpoint=meta["checkpoint_id"],n=len(records),
                               correct=sum(scores),accuracy=statistics.mean(scores),
                               **answer_overlap(records, scores, train_answers),
                               understanding=statistics.mean(meanings) if two else None,
                               oracle_execution=statistics.mean(oracles) if two else None,
                               p50_ms=percentile(wall,.5),p95_ms=percentile(wall,.95),
                               cpu_ms=statistics.mean(t["cpu_ms"] for t in times),
                               gpu_ms=statistics.mean(t["gpu_ms"] for t in times) if device.type=="cuda" else None,
                               peak_bytes=max(t["peak_bytes"] for t in times) if device.type=="cuda" else None,
                               switch_ms=statistics.mean(v) if (v:=[t["switch_ms"] for t in times if t["switch_ms"] is not None]) else None))
    return result, contract


def evaluate(args):
    destination = getattr(args,"output",None) or args.run/"evaluation"
    if destination.exists():
        raise FileExistsError(destination)
    if min(args.answer_budget,args.understanding_budget,args.repeats) < 1:
        raise ValueError("Budgets and timing repeats must be positive")
    chunk = getattr(args, "prefill_chunk_size", None)
    sampler = getattr(args, "ins_sampler", "eager")
    if chunk is not None and chunk < 1 or args.device != "cuda" and (sampler != "eager" or chunk is not None):
        raise ValueError("A positive prefill chunk size and CUDA Graph sampling require CUDA")
    manifest = json.loads((args.run/"manifest.json").read_text())
    names = ("dev",) if manifest["smoke"] else (
        ("dev", "test") if "workbook" in manifest else ["blind/"+g for g in GROUPS]
    )
    splits = {g: read_split(args.run,manifest,g) for g in names}
    train = read_split(args.run,manifest,"train")
    train_answers = {record["answer"] for record in train}
    destination.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        folder = Path(tmp)/"report"
        folder.mkdir()
        rows, contracts = [], []
        with (folder/"predictions.jsonl").open("w",encoding="utf8") as stream:
            for arm in ("A","B","C"):
                group,contract = evaluate_arm(args,manifest,splits,arm,stream,train_answers)
                rows.extend(group)
                contracts.append({k:v for k,v in contract.items() if k not in ("arm","weights")})
        if not contracts[0]==contracts[1]==contracts[2]:
            raise ValueError("A/B/C training contracts differ beyond task weights")
        with (folder/"training.jsonl").open("w",encoding="utf8") as journal:
            stats = [training_stats(args.run,arm,args.steps,train,journal) for arm in ("A","B","C")]
        write_json(folder/"training_summary.json",stats)
        with (folder/"summary.csv").open("w",encoding="utf-8-sig",newline="") as stream:
            writer = csv.DictWriter(stream,fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        lines = ["# 三组训练对照", "",
                 "本次只验证开发样例上的运行路径。正式盲测及联合训练的效果仍待验证。" if manifest["smoke"]
                 else "结果分别来自工作簿中冻结的验证集和测试集。两者均未用于分词器训练或梯度更新。" if "workbook" in manifest
                 else "以下结果来自冻结的盲测集，使用最后一次预定更新的权重。新问法组可复用训练中见过的执行输入。",
                 "", f"种子 {manifest['seed']}，每组 {args.steps} 次更新，每题计时 {args.repeats} 次。设备 {args.device}。"
                 "耗时测量关闭理解展示和轨迹导出，包含完整请求；标准理解的执行结果仅用于诊断。",
                 "", "|分组|训练组|路径|答案正确|理解正确率|标准理解执行正确率|P50 / P95 (ms)|CPU (ms)|峰值显存 (MiB)|",
                 "|---|---|---|---:|---:|---:|---:|---:|---:|"]
        for r in rows:
            def pct(key):
                return "不适用" if r[key] is None else f"{r[key]:.1%}"
            peak = "不适用" if r["peak_bytes"] is None else f"{r['peak_bytes']/2**20:.2f}"
            lines.append(f"|{r['group']}|{r['arm']}|{r['route']}|{r['correct']}/{r['n']}|{pct('understanding')}|"
                         f"{pct('oracle_execution')}|{r['p50_ms']:.2f} / {r['p95_ms']:.2f}|{r['cpu_ms']:.2f}|{peak}|")
        lines += ["", "## 按训练集是否包含相同答案统计", "",
                  "按完整答案原文匹配，逐行计分。相同答案可能对应不同问法。", "",
                  "|分组|训练组|路径|已见答案正确数 / 题数|未见答案正确数 / 题数|",
                  "|---|---|---|---:|---:|"]
        for r in rows:
            def score(prefix):
                n = r[f"{prefix}_answer_n"]
                return f"{r[f'{prefix}_answer_correct']}/{n}" if n else "无样本"
            lines.append(f"|{r['group']}|{r['arm']}|{r['route']}|{score('seen')}|{score('unseen')}|")
        lines += ["", "## 训练曝光", "",
                  f"公共初始权重 SHA256 为 `{manifest['initial_sha256']}`。每个任务先累计本次更新内全部卡及微批的监督 token，再按配置加权。",
                  "", "|组|原始记录覆盖|原始记录曝光|重复执行输入曝光|非填充输入 / 总容量|监督 token|训练更新耗时 (s)|",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for s in stats:
            lines.append(f"|{s['arm']}|{s['distinct_sources']}/{s['sources']}|{s['exposures']}|"
                         f"{s['repeated_execution_inputs']}|{s['nonpadding_inputs']}/{s['input_capacity']}|"
                         f"{s['supervised_targets']}|{s['update_seconds']:.3f}|")
        lines += ["", "## 配对差值", ""]
        for group in splits:
            a,b,c,d = [r for r in rows if r["group"]==group]
            for name,x,y in (("C 直接相对 A",c,a),("C 两阶段相对 B",d,b),("同一 C 两阶段相对直接",d,c)):
                lines.append(f"- {group}，{name}：答案准确率差 {(x['accuracy']-y['accuracy'])*100:+.1f} 个百分点，"
                             f"P50 耗时差 {x['p50_ms']-y['p50_ms']:+.2f} ms。")
            lines.append(f"- {group}，C 相对 B 的理解完全匹配率差 {(d['understanding']-b['understanding'])*100:+.1f} 个百分点。")
        if manifest.get("workbook", {}).get("kept_all_rows"):
            lines += ["", "按工作簿原始划分保留每一行。未见答案按完整字符串区分，问法和局部内容仍可能重叠。"]
        elif not manifest["template_ids_complete"]:
            lines += ["", "原始记录未全部提供 template_id。已核对问题与标准理解的重叠，模板是否未见须由语料提供方核验。"]
        if "tokenizer" in manifest:
            lines += ["", tokenizer_description(manifest["tokenizer"])]
        lines += ["", "训练日志逐次记录各任务的原始交叉熵、加权贡献、有效 token 数、梯度范数及原始行号。"
                  "记录数和计算容量分别统计，单种子结果只描述本次数据与配置。"]
        (folder/"报告.md").write_text("\n".join(lines)+"\n",encoding="utf8")
        write_json(folder/"settings.json",dict(contract=contracts[0], answer_budget=args.answer_budget,
                   understanding_budget=args.understanding_budget,repeats=args.repeats,evaluation_device=args.device,
                   prefill_chunk_size=chunk, instruction_sampler=sampler,
                   weights={arm: json.loads((args.run/arm/f"meta_{args.steps:06d}.json").read_text())
                            ["instruction_comparison"]["contract"]["weights"] for arm in ("A","B","C")}))
        folder.rename(destination)
