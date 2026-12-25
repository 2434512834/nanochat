"""Bilingual UI resources and reviewable technical translation pairs."""
from collections import Counter
import re


_COMPONENTS = (("网关", "gateway"), ("调度器", "scheduler"), ("采集器", "collector"),
               ("代理服务器", "proxy server"))
_SETTINGS = (
    ("连接超时", "connection timeout", "connect_timeout", "ms"),
    ("重试间隔", "retry interval", "retry_interval", "s"),
    ("缓存容量", "cache capacity", "cache_capacity", "MiB"),
    ("采样频率", "sampling rate", "sample_rate", "Hz"),
    ("上传速率", "upload speed", "upload_speed", "KiB/s"),
)
_LABELS = (("版本", "version"), ("配置键", "configuration key"), ("使用说明", "documentation"))

# Extract whole spans, including delimiters. A new number or an extra copy of
# a protected token must invalidate the line even if the original is present.
_SPAN = re.compile(
    r"https?://[\w.\-/:?&=%#]+|\{[\w.]+\}|`[^`\n]+`|v\d+\.\d+\.\d+|"
    r"[+-]?\d+(?:\.\d+)?(?: [A-Za-z/]+)?", re.ASCII
)


def _count(text, term):
    if term.isascii():
        return len(re.findall(r"(?<![A-Za-z])" + re.escape(term) + r"(?![A-Za-z])", text))
    return text.count(term)


def _prose(source, candidate, glossary):
    original = _SPAN.sub(" ", source)
    translation = _SPAN.sub(" ", candidate)
    terms = all(_count(original, src) == _count(translation, dst) and src not in translation
                for src, dst in glossary.items())
    spans = Counter(_SPAN.findall(source)) == Counter(_SPAN.findall(candidate))
    return terms, spans


def score(rubric, text):
    """Use source fields and the supplied glossary, never a reference string."""
    kind = rubric["kind"]
    if kind not in ("localization", "technical"):
        raise ValueError("Unknown translation task")
    glossary = rubric["glossary"]
    source = rubric["source"].splitlines()
    lines = text.strip().splitlines() if isinstance(text, str) and len(text) <= 2048 else []
    partial = dict(format=0., terminology=0., preservation=0., reward=0.,
                   review_required=float(kind == "technical"))
    if len(lines) != len(source) or not all(line.strip() for line in lines):
        return partial
    checks = []
    for original, candidate in zip(source, lines):
        if kind == "technical":
            checks.append(_prose(original, candidate, glossary))
            continue
        cells = candidate.split("|")
        expected = original.split("|")
        if len(cells) != len(expected) or any(cell.count("=") != 1 for cell in cells):
            return partial
        for before, after in zip(expected, cells):
            label, value = before.split("=")
            new_label, new_value = after.split("=")
            checks.append((glossary[label] == new_label, value == new_value))
    return dict(format=1., terminology=sum(a for a, _ in checks) / len(checks),
                preservation=sum(b for _, b in checks) / len(checks),
                reward=sum(a and b for a, b in checks) / len(checks),
                review_required=partial["review_required"])


def translation(c):
    owner, = c.names(1)
    component = c.rng.choice(_COMPONENTS)
    zh, en, key, unit = c.rng.choice(_SETTINGS)
    metric = (zh, en)
    amount, number = c.values()
    slot = f"{{node_{number}}}"
    code = f"`{key}`"
    version = f"v{c.partition+1}.{c.rng.randrange(10)}.{c.index+1}"
    value = f"{amount} {unit}"
    link = f"https://docs.example.org/{version}/{number}"
    direction = c.variant(("zh_en", "en_zh"))
    src = int(direction == "en_zh")
    dst = 1 - src
    request = f"请帮{owner}把以下内容从" + ("英文译成中文" if src else "中文译成英文") + "。"

    def example(kind, instructions, texts, pairs, mistake):
        glossary = {pair[src]: pair[dst] for pair in pairs}
        table = "、".join(f"{key}→{target}" for key, target in glossary.items())
        prompt = (request + instructions + f"\n术语表为{table}。每次出现均须沿用指定译法和大小写。"
                  "只输出译文。\n" + texts[src])
        rejected = texts[dst].replace(*mistake, 1)
        return c.row(f"{kind}_{direction}", prompt, texts[dst], "rubric",
                     rubric=dict(kind=kind, source=texts[src], glossary=glossary),
                     holdout=["entity", "version"], rejected=rejected)

    fields = [[(component, slot), (_LABELS[0], version), (metric, value)],
              [(component, slot), (_LABELS[1], code), (_LABELS[2], link)]]
    if c.level >= 3:
        for row in fields:
            c.rng.shuffle(row)
    resources = ["\n".join("|".join(f"{name[i]}={item}" for name, item in row)
                           for row in fields) for i in (0, 1)]
    closed = example("localization", "仅翻译每个等号左边的界面标签。原样保留等号右边的值、分隔符、换行及字段顺序。",
                     resources, (component, metric, *_LABELS), (component[dst], component[src]))

    prose = (f"{component[0]} {slot} 已升级到 {version}。\n"
             f"请用 {code} 将{zh}设为 {value}。\n"
             f"有关{zh}的详细说明，请参阅 {link}",
             f"The {component[1]} {slot} has been upgraded to {version}.\n"
             f"Use {code} to set the {en} to {value}.\n"
             f"For details about the {en}, see {link}")
    mistake = c.rng.choice(((metric[dst], metric[src]), (value, f"{amount+1} {unit}"),
                            (slot, "{node}"), (code, key), (link, link + "/old")))
    technical = example("technical", "逐行翻译技术说明，原行保留占位符、含反引号的代码、版本号、"
                        "数值及单位、完整网址，不能增删或改写这些片段。",
                        prose, (component, metric), mistake)
    return [closed, technical]
