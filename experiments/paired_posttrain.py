"""Equal-token CPU pilot from the frozen tool-call SFT checkpoint."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import random
import resource
import time

import torch
from nanochat.training_routes.mixed_optimizer import mixed_optimizer
import torch.nn.functional as F

from experiments.tool_call import action
from nanochat.agent.session import Session
from nanochat.checkpoint_manager import build_model, save_checkpoint
from nanochat.stage_objectives import distillation_loss, dpo_loss
from scripts.kd_generate import generate, InvalidAnswer


ROOT = Path("outputs/tool_call_v1")
OUT = Path("outputs/paired-posttrain")


def sequence(tok, prompt, fields):
    ids, mask = tok.render_conversation({"messages": [
        {"role": "user", "content": prompt}, {"role": "assistant", "content": action(**fields)}]})
    return ids[:-1], [t if m else -100 for t,m in zip(ids[1:], mask[1:])]


def pack(rows):
    width = max(len(x) for x,_ in rows)
    return (torch.tensor([x+[0]*(width-len(x)) for x,_ in rows]),
            torch.tensor([y+[-100]*(width-len(y)) for _,y in rows]))


def scores(logits, y):
    return -F.cross_entropy(logits.transpose(1,2), y, reduction="none").sum(1)


def evaluate(model, tok, cases):
    result = []
    for _,prompt,env,fields in cases:
        session = Session(env)
        history = [dict(role="user", content=prompt)]
        replies = []
        for turn in range(env["max_steps"]):
            try:
                reply = generate(model, tok, history, 80, temperature=0)
            except InvalidAnswer:
                break
            replies.append(reply)
            observation = session.step(reply)
            if session.done:
                break
            history.extend([dict(role="assistant", content=reply),dict(role="user", content=observation)])
        result.append(dict(prompt=prompt, passed=session.passed, replies=replies))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=["baseline", "sft", "wording", "dpo", "kd"])
    parser.add_argument("seed", type=int)
    parser.add_argument("--steps", type=int, default=32)
    a = parser.parse_args()
    overall_started = time.perf_counter()
    torch.set_num_threads(2)
    torch.manual_seed(a.seed)
    cpu = torch.device("cpu")
    model,tok,meta = build_model(ROOT/"sft",600,cpu,"eval")
    suite = json.loads((ROOT/"suite.json").read_bytes())
    cases = suite["cases"][:24]
    rewrites = [list(c) for c in cases]
    for c,p in zip(rewrites, Path("eval/tool_call_paraphrases_v1.txt").read_text().splitlines(), strict=True):
        c[1] = p
    dest = OUT / f"{a.arm}-{a.seed}-{a.steps}"
    dest.mkdir(parents=True,exist_ok=True)
    report = dict(source=meta["checkpoint_id"], arm=a.arm, seed=a.seed, steps=0)
    if a.arm != "baseline":
        start = time.perf_counter()
        pairs = []
        changed = 0
        for line in (ROOT/"training_pairs.jsonl").read_bytes().splitlines():
            pair = json.loads(line)
            original_prompt = effective_prompt = pair["prompt"]
            positive = sequence(tok, original_prompt, pair["positive"])
            for fields in pair["negatives"].values():
                negative = sequence(tok,pair["prompt"],fields)
                if len(negative[0]) == len(positive[0]):
                    if a.arm == "wording":
                        target = pair["positive"]
                        path, col, op = (target[k] for k in ("path","column","operation"))
                        zh = {"mean":"平均数","median":"中位数","sum":"总和","max":"最大值"}[op]
                        en = {"mean":"average","median":"median","sum":"sum","max":"maximum"}[op]
                        if pair["prompt"].isascii():
                            templates = [f"{col} in {path}: {en}",f"{en} for {path} / {col}",
                                         f"{path}, {col}: {en}",f"Get {en} ({path}, {col})"]
                            tails = ("","?"," please","."," please.")
                        else:
                            templates = [f"{path}，{col}：{zh}",f"{col}在{path}里的{zh}",
                                         f"{path} 的 {col}，取{zh}",f"请给出{path}的{col}的{zh}"]
                            tails = ("","。","是多少？","呢","？","。谢谢")
                        for prompt in (t+s for t in templates for s in tails):
                            variant = sequence(tok,prompt,target)
                            if len(variant[0]) == len(positive[0]) and variant[1].count(-100)==positive[1].count(-100):
                                positive = variant
                                effective_prompt = prompt
                                changed += 1
                                break
                    pairs.append((positive, negative, effective_prompt))
                    break
        report.update(eligible_pairs=len(pairs), changed_prompts=changed, prepare_seconds=time.perf_counter()-start)
        guide = None
        guide_setup_seconds = 0.
        if a.arm in ("dpo","kd"):
            guide_started = time.perf_counter()
            guide,_,gmeta = build_model(ROOT/("full_pair" if a.arm=="kd" else "sft"),600,cpu,"eval")
            guide_setup_seconds = time.perf_counter() - guide_started
            report["guide_id"] = gmeta["checkpoint_id"]
        model.train()
        opt = mixed_optimizer(model, lr=0.0001)
        rng = random.Random(a.seed)
        active = inputs = student_slots = guide_slots = guide_inputs = 0
        visited_prompts = set()
        guide_seconds = 0.
        start = time.perf_counter()
        for step in range(a.steps):
            selected = rng.sample(pairs,8)
            pos, neg, prompts = map(list, zip(*selected))
            batch_rows = pos + (neg if a.arm == "dpo" else pos)
            x,y = pack(batch_rows)
            visited_prompts.update(prompts)
            student_slots += x.numel()
            logits = model(x)
            if guide is not None:
                tick = time.perf_counter()
                with torch.no_grad():
                    target = guide(x)
                guide_seconds += time.perf_counter()-tick
                guide_slots += x.numel()
                guide_inputs += sum(len(ids) for ids, _ in batch_rows)
            if a.arm=="dpo":
                loss = dpo_loss(scores(logits,y).chunk(2),scores(target,y).chunk(2),0.1)[0].mean()
            elif a.arm=="kd":
                loss = distillation_loss(logits,target,y,2.,0.5)
            else:
                loss = F.cross_entropy(logits.flatten(0,1),y.flatten())
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite training loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            active += int(y.ne(-100).sum())
            inputs += sum(len(ids) for ids, _ in batch_rows)
        elapsed = time.perf_counter()-start
        report.update(steps=a.steps, supervised_tokens=active, input_tokens=inputs, train_seconds=elapsed,
                      student_input_slots=student_slots, guide_input_tokens=guide_inputs, guide_input_slots=guide_slots,
                      unique_training_prompts=len(visited_prompts), total_prompt_visits=a.steps * 8,
                      repeated_prompt_visits=a.steps * 8 - len(visited_prompts),
                      positive_sequences=a.steps * (8 if a.arm == "dpo" else 16),
                      negative_sequences=a.steps * (8 if a.arm == "dpo" else 0),
                      guide_setup_seconds=guide_setup_seconds, guide_seconds=guide_seconds, generated_teacher_tokens=0,
                      student_input_tokens_per_second=inputs/elapsed,
                      process_peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
        save_checkpoint(dest,a.steps,model.state_dict(),None,
                        dict(step=a.steps, model_config=asdict(model.config), source_checkpoint_id=meta["checkpoint_id"]),
                        tokenizer=tok)
        model,tok,_ = build_model(dest,a.steps,cpu,"eval")
    for name,items in (("original",cases),("rewrite",rewrites)):
        report[name] = evaluate(model,tok,items)
    report["scores"] = {name:sum(r["passed"] for r in report[name]) for name in ("original","rewrite")}
    report["elapsed_seconds_including_eval"] = time.perf_counter() - overall_started
    (dest/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print(dest, report["scores"], flush=True)


if __name__ == "__main__":
    main()
