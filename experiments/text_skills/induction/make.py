"""Finite-rule Chinese induction tasks, using only the Python standard library."""
from __future__ import annotations
import argparse, json, random
from pathlib import Path

SPLITS = ("train", "validation", "test")
OPS = ("加2", "乘2", "减3")
COL = "ABCDEF"


def rules(split):
    # Each split uses all six signals and all three transforms, in disjoint pairs.
    i = SPLITS.index(split)
    return tuple((j, (j//2+i) % 3) for j in range(6))


def value(rule, x):
    j, op = rule
    a = x[j]
    return (a+2, a*2, a-3)[op]


def name(rule):
    return COL[rule[0]]+OPS[rule[1]]


def compatible(space, obs):
    return [r for r in space if all(value(r, x)==y for x,y in obs)]


def predict(space, obs, target):
    outputs = {value(r, target) for r in compatible(space, obs)}
    if not outputs:
        return "记录冲突"
    if len(outputs) > 1:
        return "无法判断"
    return str(outputs.pop())


def show(x):
    return "（" + "，".join(map(str,x)) + "）"


def line(x, y):
    return f"{show(x)} 得到 {y}。"


def case(rng, split, i):
    pool = rules(split)
    pair = i%3
    j = pair*2
    possible = list(pool[j:j+2])
    chosen = rng.choice(possible)
    wrong = next(r for r in possible if r != chosen)
    def newrow(tie=False):
        a = rng.sample(range(4, 32), 6)
        # All rows have one repeated pair, even the informative probes.
        k = j if tie else (j + rng.choice((2, 4))) % 6
        a[k+1] = a[k]
        return tuple(a)
    def examples():
        observed = []
        for _ in range(50):
            x = newrow(True)
            observed.append((x,value(chosen,x)))
            if len(observed)>=2 and compatible(pool,observed)==possible:
                return observed
        raise RuntimeError("could not create ambiguous observations")
    obs = examples()
    prompt_rules=list(pool)
    rng.shuffle(prompt_rules)
    intro = ("每行六个整数依次是 A、B、C、D、E、F。整批只使用以下规则中的一条，"
             "每条规则先按字母选列，再执行指定运算。候选为"+"、".join(map(name,prompt_rules))+"。\n"
             +"\n".join(line(x,y) for x,y in obs))
    target = newrow()
    tied = newrow(True)
    probe = newrow()
    decoy = newrow(True)
    if len({x for x,_ in obs}|{target,tied,probe,decoy}) != len(obs)+4:
        return case(rng,split,i)
    good = value(chosen,probe)
    more = obs+[(probe,good)]
    if compatible(pool,more)!=[chosen]:
        raise AssertionError("probe must isolate a single rule")
    options=[decoy,probe]
    rng.shuffle(options)
    answer = "甲乙"[options.index(probe)]
    def row(kind, question, label, history=None):
        turns = list(history or []) + [dict(role="user",content=question),
                                       dict(role="assistant",content=label)]
        return {"task":kind,"group_id":f"induction-{split}-{i:05d}","messages":turns}
    ask = ("\n只回答整数。若多个相容规则会给出不同答案，回答“无法判断”。"
           "若没有相容规则，回答“记录冲突”。请预测")
    yield row("ambiguous",intro+ask+show(target)+"。",predict(pool,obs,target))
    yield row("consensus",intro+ask+show(tied)+"。",predict(pool,obs,tied))
    question = (intro+"\n只能再查看一行的结果。哪行能区分所有剩余规则？"
                +f"甲为{show(options[0])}，乙为{show(options[1])}。只答甲或乙。")
    request = row("choose_probe",question,answer)
    yield request
    yield row("after_probe",f"已查到{answer}的结果为 {good}。现在预测{show(target)}，只写整数。",
              predict(pool,more,target),request["messages"])
    for kind, guess in (("correct",wrong), ("retain",chosen)):
        yield row(kind,intro+f"\n有人猜测规则是“{name(guess)}”。新核实的记录为"
                  +line(probe,good)+"请根据全部记录重新判断，只回答准确的规则名。",name(chosen))
    # Both surviving rules disagree with this additional result.
    bad = value(chosen,tied)+1
    conflict = obs+[(tied,bad)]
    yield row("inconsistent",intro+"\n"+line(tied,bad)+ask+show(target)+"。",
              predict(pool,conflict,target))


def generate(split, count, seed=20261224):
    if type(count) is not int or count<=0:
        raise ValueError("positive group count required")
    rng=random.Random(f"induction-v1/{split}/{seed}")
    return [row for i in range(count) for row in case(rng,split,i)]


def save(path, rows):
    with path.open('x',encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row,ensure_ascii=False)+"\n")


def write(out, n, seed):
    if n<=0:
        raise ValueError("positive group count required")
    data={s:generate(s,n if s=="train" else max(3,n//3),seed) for s in SPLITS}
    seen=set()
    for records in data.values():
        prompts={m["content"] for row in records for m in row["messages"] if m["role"]=="user"}
        if not seen.isdisjoint(prompts):
            raise ValueError("shared user turns across splits, change seed")
        seen.update(prompts)
    out.mkdir(parents=True,exist_ok=False)
    for s in SPLITS[:2]:
        save(out/(s+".jsonl"),data[s])
    # Last-turn completion only. after_probe receives an oracle first action.
    import hashlib
    test=data["test"]
    random.Random(str(seed)+"shuffle").shuffle(test)
    public,private=[],[]
    for row in test:
        turns=row["messages"][:-1]
        idx=hashlib.sha256(json.dumps(turns,ensure_ascii=False).encode()).hexdigest()[:24]
        public.append(dict(id=idx,messages=turns))
        private.append(dict(id=idx,task=row["task"],group_id=row["group_id"],
                            answer=row["messages"][-1]["content"]))
    if len({r["id"] for r in public})!=len(public):
        raise ValueError("duplicate evaluation prompts")
    save(out/'test_prompts.jsonl',public)
    save(out/'test_gold.jsonl',private)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--groups",type=int,default=9)
    p.add_argument("--seed",type=int,default=20261224)
    args=p.parse_args()
    write(args.out,args.groups,args.seed)
