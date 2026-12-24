"""Deterministic paired training prompts. All answer positions use next-token labels."""

from functools import lru_cache
import random

import torch

from . import prompt_copy as pc

SEED = 2026122501
DEMO = {"1234", "5678", "8652"}
QUESTIONS = (
    "{}对应的数字：", "哪组数属于{}？", "请抄出{}的四位数字：",
    "请给出{}的数值：", "写下{}的号码：", "请查询{}的编号。",
    "{}的代码是多少？", "我想知道{}的密码。", "请说出{}的四位编码。",
    "告诉我{}的编号", "请提供{}的序号。", "{}的编号是什么？",
    "只写{}密码。", "请找出{}的数值。", "查找{}对应的号码。",
    "那么{}呢？", "请问{}的登记号码是多少？", "给我{}的卡号。",
)
FORMS = ("{}：{}", "{}的编号是{}","{}编号为{}", "{}的密码是{}", "{}密码是{}",
         "{}的代码为{}", "{}号码：{}", "{}的登记号码是{}", "{}的序号为{}", "{} = {}")
COPY = ("抄写：{}\n答案：", "把号码重复一遍：{}", "数字是{}，请复述。", "复制{}",
        "照录编码。\n{}", "请记下{}\n回答：", "写出下列数字。\n{}", "编号为{}，照写。")
FILL = ("通知：后天图书馆闭馆。\n","工作安排已更新。\n","交通路线详见附表。\n",
        "操场今日开放。\n","说明：请保管好物品。\n","活动时间待定。\n")


@lru_cache
def values():
    return tuple(n for n in pc.pool()[0] if n not in DEMO)


@lru_cache
def alphabet(tok):
    excluded = set(pc.UNSEEN + "苹果香蕉小明")
    return tuple(chr(i) for i in range(0x4e00,0x9fa6)
                 if chr(i) not in excluded and len(tok.encode(chr(i))) == 1)


def examples(tok, index, pairs, long):
    rng = random.Random(SEED + index)
    for _ in range(pairs):
        nums = rng.sample(values(), 6)
        if not long and rng.random() < 0.14:
            template = rng.choice(COPY)
            for v in nums[:2]:
                yield template.format(v),v
            continue
        size = rng.choice((2,3,4,5,6)) if long or rng.random() < 0.32 else 2
        k = rng.choice((1,1,2,2,3))
        if not long and rng.random()<0.30:
            names = rng.sample(pc.NAMES,size)
        else:
            chars = rng.sample(alphabet(tok), k*size)
            names = ["".join(chars[i:i+k]) for i in range(0,len(chars),k)]
        if long:
            # Keep paragraphs intact and measure the actual token budget.
            paras = rng.choices(FILL,k=1500)
            total = 0
            lengths = {p:len(tok.encode(p)) for p in FILL}
            for n,p in enumerate(paras):
                total += lengths[p]
                if total >= 11800:
                    break
            body = paras[:n+1]
            form = rng.choice(FORMS)
            for name,v in zip(names,nums[:size],strict=True):
                body.insert(rng.randrange(len(body)+1),form.format(name,v)+"。\n")
            text = "".join(body)
        else:
            form = rng.choice(FORMS) if rng.random() < 0.70 else FORMS[0]
            parts = [form.format(name,v) for name,v in zip(names,nums[:size],strict=True)]
            text = rng.choice(("，","，","。\n","；")).join(parts)+"。\n"
            for _ in range(rng.randrange(4)):
                para = rng.choice(FILL)
                text = text+para if rng.random()<0.65 else para+text
        query = rng.choice(QUESTIONS)
        for pick in rng.sample(range(size),2):
            yield text+query.format(names[pick]),nums[pick]


def assemble(tok, rows, long):
    answer_end = tok.encode_special("<|assistant_end|>")
    prompts,targets = [],[]
    for text,answer in rows:
        ids = tok.render_next_turn(text)
        digits = tok.encode(answer)
        if len(digits)!=4 or digits!=list(answer.encode()) or answer not in allowed():
            raise ValueError("Unexpected or reserved answer")
        prompts.append(ids+digits)
        targets.append(digits+[answer_end])
    length = max(map(len,prompts))
    limit = 12288 if long else 256
    if length>limit or long and min(map(len,prompts))<11800:
        raise ValueError("Prompt outside training budget")
    x = torch.full((len(prompts),length),tok.get_bos_token_id(),dtype=torch.long)
    for dest,p in zip(x,prompts,strict=True):
        dest[:len(p)] = torch.tensor(p)
    pos = torch.tensor(list(map(len,prompts)))[:,None] + torch.arange(-5,0)
    return x,pos,torch.tensor(targets)


@lru_cache
def allowed():
    return frozenset(values())
