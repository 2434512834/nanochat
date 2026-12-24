"""Frozen A1 paired transfer probes. Use prompt_copy.predict(net, tok, "chat", cases())."""

from collections import Counter
import random

from . import confirm_copy, copy_curriculum, copy_transfer
from . import prompt_copy as pc

SEED = 2026122411
DEMO_VALUES = {"1234", "5678", "8652"}
# Digest of (text hash, rendered token hash, length) in evaluation order with the A1 snapshot.
PROMPTS = "c72d318020996691526321b53d8c1f84192f706104af01c0fc3889e9fc9166fc"

SHORT = (
    "陶壶 竹篮 铜锁 布袋 钢笔 纸盒 皮球 毛毯 铁锤 书架 领带 钱包 棉衣 鞋带 画板 手套 "
    "红旗 蓝帽 绿茶 黄瓜 板凳 花盆 键盘 耳环 扇子 饭盒 蜡烛 牙刷 邮票 相框 银盘 滑板"
).split()
LONG = (
    "车票 地毯 竹笛 折扇 茶杯 沙发 钥匙 灯泡 皮鞋 书包 竹筒 胶带 口琴 油瓶 纱布 铜牌 铁钉 铜镜 "
    "麻袋 药盒 纸船 铜鼓 瓷碗 银针 酒杯 铁锅 皮盒 铜杯 纸伞 钢丝 耳钉 树枝 布鞋 牙膏 皮带 玉佩"
).split()
FORMS = (
    ("{a}的货号是{x}，{b}的货号是{y}。", "能告诉我{}的货号吗？"),
    ("{a}登记为{x}，{b}登记为{y}。", "{}登记的是哪个号码？"),
    ("清单上写着，{a}编号为{x}，{b}编号为{y}。", "请报一下{}的编号。"),
    ("给{a}贴上标签{x}，再给{b}贴上标签{y}。", "{}贴的是什么号码？"),
)


def _codes():
    excluded = set().union(*pc.pool(), *pc.VALUES, DEMO_VALUES, {"1294", "6371"})
    for suite in (confirm_copy.fresh(), copy_transfer.copy_suite(), copy_curriculum.fresh()):
        excluded.update(m["expected"] for m, _ in suite)
    pool = [f"{i:04}" for i in range(10000) if f"{i:04}" not in excluded]
    return random.Random(SEED).sample(pool, len(SHORT) + len(LONG))


def _documents(pair, records):
    # Six intact documents. Vary the location of the record within each document.
    rng = random.Random(SEED + 1 + pair)
    filler = (
        "展馆本周正常开放。",
        "花市午后开始营业。",
        "档案馆开放预约。",
        "车站每天照常运营。",
        "气温预计继续回升。",
    )
    for title, record in zip("甲乙丙丁戊己", records, strict=True):
        lines = rng.choices(filler, k=219)
        if record:
            lines.insert(rng.randrange(40, 180), record)
        yield f"【简报{title}】\n" + "\n".join(lines) + "\n"


def _case(group, pair, side, expected, text):
    return dict(group=group, pair=pair, side=side, expected=expected, body=pc.digest(text.encode())), text


def cases():
    codes = _codes()
    for i in range(16):
        a, b = SHORT[2 * i : 2 * i + 2]
        x, y = codes[2 * i : 2 * i + 2]
        body, ask = FORMS[i % len(FORMS)]
        evidence = body.format(a=a, b=b, x=x, y=y) + "\n"
        for side, (name, value) in enumerate(((a, x), (b, y))):
            yield _case("short", i, side, value, evidence + ask.format(name))

    # Each document is queried twice across the suite. Four distractors per pair.
    for i in range(6):
        offset = 6 * i
        names = LONG[offset : offset + 6]
        values = codes[len(SHORT) + offset : len(SHORT) + offset + 6]
        records = [f"{k}的入库编号为{v}。" for k, v in zip(names, values, strict=True)]
        evidence = "".join(_documents(i, records))
        for side, j in enumerate((i, (i + 3) % 6)):
            yield _case("multi", i, side, values[j], evidence + f"请查一下{names[j]}的入库编号。")

    # User examples are public and have no bearing on the independent transfer scores.
    for side, (k, v) in enumerate((("苹果", "1234"), ("香蕉", "5678"))):
        yield _case("demo", 0, side, v, f"苹果的编号是1234，香蕉的编号是5678。\n请告诉我{k}的编号。")
    docs = _documents(6, ["", "", "小明的保险柜密码是8652。", "", "", ""])
    yield _case("demo", 1, 0, "8652", "".join(docs) + "小明的保险柜密码是多少？")


def score(rows):
    suite = list(cases())
    pc.require(len(rows) == len(suite), "Incomplete holdout")
    inputs = [(r["body"], r["prompt_sha256"], r["input_tokens"]) for r in rows]
    pc.require(pc.hash_rows(inputs) == PROMPTS, "Prompt or length drift")
    counts = {
        g: Counter(n=0, strict=0, pairs=0, both=0, changed=0, terminated=0)
        for g in ("short", "multi", "demo")
    }
    previous_ids, previous_ok = None, False
    for row, (meta, _) in zip(rows, suite, strict=True):
        pc.require(all(type(row[k]) is type(v) and row[k] == v for k, v in meta.items()), "Wrong case")
        ids = row["ids"]
        pc.require(
            "error" not in row
            and type(row["terminal"]) is int
            and row["terminal"] == 260
            and isinstance(row["prediction"], str)
            and isinstance(ids, list)
            and type(row["output_tokens"]) is int
            and row["output_tokens"] == len(ids) <= 16
            and row["stop"] == ("budget" if len(ids) == 16 else "end")
            and all(type(x) is int and 0 <= x < 13000 and x != 260 for x in ids),
            "Invalid generation",
        )
        if all(48 <= x <= 57 for x in ids):
            pc.require(bytes(ids).decode() == row["prediction"], "Prediction and raw digits disagree")
        stats = counts[meta["group"]]
        correct = ids == list(meta["expected"].encode()) and row["stop"] == "end"
        stats["n"] += 1
        stats["strict"] += correct
        stats["terminated"] += row["stop"] == "end"
        if meta["side"]:
            stats["pairs"] += 1
            stats["both"] += correct and previous_ok
            stats["changed"] += ids != previous_ids
        previous_ids, previous_ok = ids, correct
    return {k: dict(v) for k, v in counts.items()}
