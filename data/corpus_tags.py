"""Interpretable corpus labels. No normalization here is written to the source."""
import re
import unicodedata

_HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\U00020000-\U000323af]")
_LATIN = re.compile(r"[A-Za-z]")
_EN_WORDS = re.compile(r"[A-Za-z]{2,}")
_OTHER_SCRIPT = re.compile(r"[\u3040-\u30ff\uac00-\ud7af\u0400-\u04ff\u0600-\u06ff]")
_RULES = {
    "code": re.compile(
        r"^\s*(?:def\s+[a-z_]\w*\s*\(|(?:from\s+[\w.]+\s+)?import\s+[\w.]+|#include\s*[<\"]|"
        r"function\s+\w+\s*\(|(?:const|let|var)\s+\w+\s*=|public\s+(?:class|static)\b|"
        r"select\s+.+?\s+from\s+\w+|print\s*\(.+\)\s*$)|"
        r"(?:\x60{3}|~~~)\s*(?:python|java|js|sql|c\+\+|rust|go|sh|bash|cpp|typescript)\b|"
        r"编写(?:一个|一段)?(?:程序|代码|函数)|(?:python|javascript|sql|java|c\+\+).{0,24}"
        r"(?:函数|表达式|列表|字典|数组|实现|报错|查询|循环|排序|怎么写|求解)",
        re.I | re.M,
    ),
    "math": re.compile(
        r"\\(?:frac|sqrt|sum|int|lim|begin\{equation\})\b|"
        r"(?:求解|解方程|计算下列|求函数|证明|计算).{0,36}(?:[=+*/×÷^]|方程|积分|导数|概率|面积|数列|极限)|"
        r"(?:概率是|实付|还剩|相当于|对应实际)(?:多少|几)|比例尺|最小公倍数|简短列式|"
        r"\b(?:convert\s+\d+(?:\.\d+)?\s+\w+\s+to\s+\w+|sum of the elements)\b|"
        r"\d+\s*(?:分|米|元|分钟|小时|人|本|个|秒).{0,55}(?:多少|几分钟|几个|几本)|"
        r"(?:求导数|求极限|求积分|求定积分|求不定积分|解下列方程|化简下式|勾股定理|一元二次方程)|"
        r"\b(?:solve (?:for|the equation)|differentiate|evaluate the integral|find the derivative)\b|"
        r"(?<![\w.])(?:\d{1,8}(?:\.\d+)?|[xyz])\s*[-+*/×÷^]\s*(?:\d{1,8}|[xyz])"
        r"\s*(?:[=＝]|等于|是多少|得几)|(?:计算|求值|算出|算一下)\s*\d+\s*[+×÷*/-]\s*\d+",
        re.I,
    ),
    "science": re.compile(r"(?:求|计算|解释|实验|根据).{0,24}(?:加速度|电阻|动能|摩尔质量|光合作用|化学方程式|牛顿定律)"),
    "logic": re.compile(r"逻辑推理题|根据(?:下列|以上|以下)?前提|能否(?:据此)?推出|谁在最[左右]|最后到达者|\bsyllogism\b", re.I),
    "extraction": re.compile(r"(?:仅|只)?提取.{0,15}(?:订单号|域名|编号|地址)|从文本中找出|extract the (?:hostname|domain)", re.I),
    "transformation": re.compile(r"倒序排列|去重后.{0,10}排列|转为.{0,18}格式|连字符替换为"),
    "evidence": re.compile(r"依据这句话回答|根据(?:给定|以下)(?:材料|资料|文本)回答"),
    "chinese": re.compile(r"成语.{0,16}(?:哪个字|意思|含义)|(?:近义词|反义词)是什么"),
    "translation": re.compile(r"翻译(?:成|为|以下|下列)|译成(?:中文|英文|英语|汉语)|\btranslate(?: .{1,40})? into\b", re.I),
    "writing": re.compile(r"(?:请|帮我|帮忙)(?:写一|撰写|改写|润色|扩写|续写|总结下列)|(?:改写|总结)以下"),
}
_ALIASES = {"coding": "code", "programming": "code", "mathematics": "math", "arithmetic": "math"}


def classify(parts: list[str], *, domain: str = "", pairs: int = 0) -> dict:
    """Count complete pairs, independently label language and subject, retain overlaps."""
    if not parts or not all(isinstance(part, str) for part in parts):
        raise ValueError("classification requires non-empty string parts")
    if type(pairs) is not int or pairs < 0 or 2 * pairs > len(parts):
        raise ValueError("invalid number of complete pairs")
    text = "\n".join(parts)
    han = len(_HAN.findall(text))
    latin = len(_LATIN.findall(text))
    if _OTHER_SCRIPT.search(text):
        language = "mixed" if han or latin else "other"
    elif han:
        language = "mixed" if latin >= max(8, han) and len(_EN_WORDS.findall(text)) >= 2 else "zh"
    else:
        language = "en" if latin and len(_EN_WORDS.findall(text)) >= 2 else "other"
    form = "multi_turn" if pairs >= 2 else "single_turn" if pairs else "text"
    domain = domain.strip().lower()
    declared = _ALIASES.get(domain, domain)
    topics = [declared] if declared in {*_RULES, "evidence", "reasoning", "chinese", "agent"} else []
    # Never join separate dialogue turns when recognizing a formula or snippet.
    for part in parts:
        signal = unicodedata.normalize("NFKC", part)
        if han:
            signal = re.sub(r"(?<=[\u3400-\u9fff]) +(?=[\u3400-\u9fff])", "", signal)
        for name, pattern in _RULES.items():
            if name not in topics and pattern.search(signal):
                topics.append(name)
    topic = topics[0] if topics else "general"
    return dict(language=language, form=form, pairs=pairs, topic=topic,
                labels=[language, form, *(topics or [topic])], category=topic if topics else f"{language}_{form}")
