"""Train read and CSV median actions and compare held-out episodes on identical budgets."""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import random

import torch
from nanochat.training_routes.mixed_optimizer import mixed_optimizer

from experiments.tool_cold_start import action, example, task
from nanochat.agent.session import Session
from nanochat.checkpoint_manager import build_model, save_checkpoint
from nanochat.gpt import GPT
from scripts.kd_generate import generate, InvalidAnswer


def stats_case(path, column, value, rng, verbose, varied=False):
    other = (value + 3) % 10
    pairs = list(zip([value - 1, value + 4, value], [other + 4, other, other - 1]))
    if varied:
        lo = rng.randint(1, 9)
        hi = rng.choice([lo, 1, 3, 7])
        left = [value-lo, value, value+hi]
        right = [other-2, other, other+3]
        rng.shuffle(right)
        pairs = list(zip(left, right))
    rng.shuffle(pairs)
    table = f"{column},other\n" + "".join(f"{a},{b}\n" for a, b in pairs)
    env = dict(interactive=True, tools=["read", "stats"], max_steps=2,
               files={path: table, "decoy.csv": table.replace(column, "spare", 1)},
               goal=dict(required=["stats"], answer=value))
    prompt = (f"JSON tools: stats(path,column),finish(answer). Median {path} column {column}?"
              if verbose else f"Median {path} column {column}?")
    return prompt, env


def encode(tok, prompt, env, fields):
    sess = Session(env)
    call = action(**fields)
    obs = sess.step(call)
    finish = action(tool="finish", answer=env["goal"]["answer"])
    sess.step(finish)
    assert sess.passed
    messages = [dict(role=r, content=t) for r, t in
                (("user", prompt), ("assistant", call), ("user", obs), ("assistant", finish))]
    ids, mask = tok.render_conversation(dict(messages=messages))
    return ids[:-1], [t if m else -1 for t, m in zip(ids[1:], mask[1:])]


def evaluate(model, tok, cases, reply_budget=32):
    rows = []
    model.eval()
    for index, (group, prompt, env, target) in enumerate(cases):
        for attempt in range(5):
            sess = Session(env)
            history = [dict(role="user", content=prompt)]
            trace = []
            first = {}
            for turn in range(env["max_steps"]):
                try:
                    reply = generate(model, tok, history, reply_budget, temperature=0.8 if attempt else 0,
                                     seed=index * 1000 + attempt * 10 + turn)
                except InvalidAnswer as exc:
                    trace.append(dict(error=str(exc)))
                    break
                obs = sess.step(reply)
                trace.append(dict(reply=reply, observation=obs))
                if turn == 0:
                    try:
                        obj = json.loads(reply)
                        if isinstance(obj, dict):
                            first = obj
                    except ValueError:
                        pass
                if sess.done:
                    break
                history.extend([dict(role="assistant", content=reply), dict(role="user", content=obs)])
            rows.append(dict(group=group, index=index, attempt=attempt, target=target,
                             **{k: first.get(k) == v for k, v in target.items()},
                             passed=sess.passed, trace=trace))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, default=Path("outputs/tool_cold_start_confirm/checkpoint"))
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--updates", type=int, default=2200)
    ap.add_argument("--source-step", type=int, default=2400)
    ap.add_argument("--varied", action="store_true")
    ap.add_argument("--counterfactual", action="store_true",
                    help="Reopen a completed run and retest changed CSV contents with fixed prompts and sums")
    ap.add_argument("--budget-ab", action="store_true", help="Repeat paired evaluation with 64 tokens per action")
    ap.add_argument("--average-with", type=Path, help="Evaluate equal-weight averaging with the specified parent")
    ap.add_argument("--reply-budget", type=int, default=64)
    args = ap.parse_args()
    if args.counterfactual or args.budget_ab or args.average_with:
        torch.set_num_threads(2)
        report = json.loads((args.output/"comparison.json").read_text())
        model, tok, _ = build_model(args.output/"checkpoint", report["updates"], torch.device("cpu"), "eval")
        if args.average_with:
            parent, _, parent_meta = build_model(args.average_with, args.source_step, torch.device("cpu"), "eval")
            if parent_meta["checkpoint_id"] != report["source"] or parent.config != model.config:
                raise ValueError("Averaging requires the direct parent with matching architecture")
            with torch.no_grad():
                for name, param in model.named_parameters():
                    param.lerp_(parent.get_parameter(name), 0.5)
            dest = args.output/"average"
            save_checkpoint(dest, 0, model.state_dict(), None, dict(step=0, phase="tool_action_sft_average",
                            model_config=asdict(model.config), parent_ids=[report["source"], report["checkpoint_id"]]),
                            tokenizer=tok)
            saved, tok, meta = build_model(dest, 0, torch.device("cpu"), "eval")
            rows = evaluate(saved, tok, report["cases"], args.reply_budget)
            (args.output/"average.json").write_text(json.dumps(dict(checkpoint_id=meta["checkpoint_id"],
                          reply_budget=args.reply_budget, rows=rows), indent=2))
            return
        if args.budget_ab:
            parent, _, source_meta = build_model(args.source, args.source_step, torch.device("cpu"), "eval")
            if source_meta["checkpoint_id"] != report["source"]:
                raise ValueError("Budget comparison must use the original control checkpoint")
            control = GPT(replace(parent.config, sequence_len=256))
            control.load_state_dict(parent.state_dict(), strict=True)
            control.configure_attention_backend(torch.device("cpu"), "sdpa")
            paired = dict(reply_budget=64, before=evaluate(control, tok, report["cases"], 64),
                          after=evaluate(model, tok, report["cases"], 64))
            paired["stats_reference_lengths"] = [
                len(tok.encode(action(**target))) + 1 for group, _, _, target in report["cases"] if group != "read"]
            (args.output/"budget64.json").write_text(json.dumps(paired, indent=2))
            return
        changed = []
        for group, prompt, env, target in report["cases"]:
            if group != "stats":
                continue
            for value in (2, 7):
                column, path = target["column"], target["path"]
                # Both columns have the same sum. Only the requested column has the target median.
                wrong = 9 - value
                env2 = dict(env, files={**env["files"], path:
                            f"other,{column}\n{wrong},{30-value}\n0,0\n{30-wrong},{value}\n"},
                            goal=dict(required=["stats"], answer=value))
                changed.append((f"median-{value}", prompt, env2, target))
        rows = evaluate(model, tok, changed, args.reply_budget)
        extraction = []
        for _, prompt, env, target in changed:
            session = Session(env)
            call = action(**target)
            obs = session.step(call)
            history = [dict(role="user", content=prompt), dict(role="assistant", content=call),
                       dict(role="user", content=obs)]
            try:
                finish = generate(model, tok, history, args.reply_budget)
                session.step(finish)
            except InvalidAnswer as error:
                finish = str(error)
            extraction.append(dict(expected=env["goal"]["answer"], finish=finish, passed=session.passed))
        output = dict(cases=changed, rows=rows, given_correct_call=extraction)
        (args.output/f"counterfactual-{args.reply_budget}.json").write_text(json.dumps(output, indent=2))
        return
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.manual_seed(57)
    rng = random.Random(57)
    device = torch.device("cpu")
    parent, tok, meta = build_model(args.source, args.source_step, device, "eval")
    model = GPT(replace(parent.config, sequence_len=256))
    model.load_state_dict(parent.state_dict(), strict=True)
    model.configure_attention_backend(device, "sdpa")
    letters = "abcmnpvy"
    names = [a + b for a in letters for b in letters]
    hold_paths = [n + n + ".csv" for n in letters]
    hold_cols = [a + letters[(i+3) % 8] for i, a in enumerate(letters)]
    train_paths = [n + ".csv" for n in names + list(letters) if n + ".csv" not in hold_paths + ["v.csv"]]
    train_cols = [n for n in names + list(letters) if n not in hold_cols + ["y"]]
    fresh_paths = [f"{a}{letters[(i+2)%8]}{a}.csv" for i, a in enumerate(letters)]
    fresh_cols = [a + letters[(i+6)%8] + a for i, a in enumerate(letters)]
    if args.varied:
        alphabet = letters + "defg"
        extended = [a+b for a in alphabet for b in alphabet]
        extended += [a+b+c for a in letters for b in letters for c in letters]
        train_paths += [n+".csv" for n in extended if n+".csv" not in hold_paths + fresh_paths]
        train_cols += [n for n in extended if n not in hold_cols + fresh_cols]
    samples = []
    for i in range(3600 if args.varied else 1200):
        path, col = rng.choice(train_paths), rng.choice(train_cols)
        if args.varied and i % 4 == 0:
            path = rng.choice([ch+".csv" for ch in letters if ch != "v"])
            col = rng.choice([ch for ch in letters if ch != "y"])
        prompt, env = stats_case(path, col, rng.randrange(10), rng, bool(i % 2), args.varied)
        samples.append(encode(tok, prompt, env, dict(tool="stats", path=path, column=col)))
    for i, ch in enumerate("abcdefgh"):
        for j in range(8):
            if j not in (i, (i+3) % 8):
                samples.extend(example(tok, f"{ch}{j}", v) for v in range(10))
    cases = []
    # Keep evaluation independent of the number of training examples drawn.
    eval_rng = random.Random(905)
    for i, (path, col) in enumerate(zip(hold_paths, hold_cols)):
        prompt, env = stats_case(path, col, (i*3+1) % 10, eval_rng, bool(i % 2))
        cases.append(("stats", prompt, env, dict(tool="stats", path=path, column=col)))
        p = f"{'abcdefgh'[i]}{(i+3)%8}"
        prompt, env = task(p, (i*3+1) % 10)
        env["tools"] = ["read", "stats"]
        cases.append(("read", prompt, env, dict(tool="read", path=p)))
    old = json.loads(Path("outputs/hybrid_context_ab/pilot-val.jsonl").read_text())
    cases.append(("original", old["prompt"], old["environment"], dict(tool="stats", path="v.csv", column="y")))
    if args.varied:
        for i, (path, col) in enumerate(zip(fresh_paths, fresh_cols)):
            prompt, env = stats_case(path, col, (5*i+2)%10, eval_rng, bool(i%2), True)
            cases.append(("fresh", prompt, env, dict(tool="stats", path=path, column=col)))
    report = dict(source=meta["checkpoint_id"], updates=args.updates, seed=57,
                  cases=cases, train_examples=len(samples), context=256)
    length = max(len(x) for x, _ in samples)
    assert length <= model.config.sequence_len
    report["max_training_length"] = length
    xs = torch.tensor([x + [0]*(length-len(x)) for x, _ in samples])
    ys = torch.tensor([y + [-1]*(length-len(y)) for _, y in samples])
    report["reply_budget"] = args.reply_budget
    report["before"] = evaluate(model, tok, cases, args.reply_budget)
    model.train()
    optimizer = mixed_optimizer(model, lr=0.0007)
    for step in range(args.updates):
        batch = rng.sample(range(len(samples)), 12)
        optimizer.zero_grad(set_to_none=True)
        loss = model(xs[batch], targets=ys[batch])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        if (step+1) % 400 == 0:
            print(step+1, loss.item(), flush=True)
    checkpoint = args.output / "checkpoint"
    save_checkpoint(checkpoint, args.updates, model.state_dict(), None,
                    dict(step=args.updates, model_config=asdict(model.config), phase="tool_action_sft",
                         source_checkpoint_id=meta["checkpoint_id"]), tokenizer=tok)
    saved, tok, out = build_model(checkpoint, args.updates, device, "eval")
    report["checkpoint_id"] = out["checkpoint_id"]
    report["after"] = evaluate(saved, tok, cases, args.reply_budget)
    (args.output/"comparison.json").write_text(json.dumps(report, indent=2))
    for stage in ("before", "after"):
        for group in sorted({c[0] for c in cases}):
            for greedy in (True, False):
                rows = [r for r in report[stage] if r["group"] == group and (r["attempt"] == 0) == greedy]
                print(stage, group, "greedy" if greedy else "sampled", len(rows),
                      {k:sum(r.get(k, False) for r in rows) for k in ("tool","path","column","passed")})


if __name__ == "__main__":
    main()
