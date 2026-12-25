"""Bounded, non-executing text transformations. Never normalize the payload implicitly."""

import re
import unicodedata

import regex

# Closed vocabulary. Do not execute a guessed operation when a request is ambiguous.
RULES = {
    "copy": r"(?:原样|照原样|原封不动|一字不改地|不改一个字地|按原样)(?:复制|重复|输出|返回|抄写|发回|照抄|抄一遍|发给我)|照抄(?:原文|一遍)?|复制(?:原文|给我)?|不做修改，直接返回",
    "upper": r"(?:把|将)?(?:英文|英语|拉丁)?(?:字母|小写字母)?(?:全都|统一|一律|全部|都|通通)?(?:改|换|转|变)(?:换)?(?:成|为|作|到)?大写(?:字母)?|小写转大写|英文大写",
    "lower": r"(?:把|将)?(?:英文|英语|拉丁)?(?:字母|大写字母)?(?:全都|统一|一律|全部|都|通通)?(?:改|换|转|变)(?:换)?(?:成|为|作|到)?小写(?:字母)?|大写转小写|英文小写",
    "digits": r"(?:只|仅)(?:保留|留下|提取|留|要|取出|输出)(?:所有|全部)?(?:半角|阿拉伯)?数字(?:字符)?",
    "drop_digits": r"(?:去掉|删掉|去除|移除|删除|清除|删去|去|删)(?:其中的|所有的|所有|全部)?(?:半角|阿拉伯)?数字(?:字符)?",
    "spaces": r"(?:去掉|删掉|去除|移除|删除|清除|删去|去|删)(?:所有|全部)?(?:半角|普通|英文)?空格",
    "reverse": r"(?:按(?:字素簇|可见字符|用户感知字符))?(?:倒序|逆序|反向|倒过来|反过来|反转)(?:排列|输出|返回|写|写一遍|字符)?",
    "nfc": r"(?:按|用|做|转为|转换为|统一成|改成|转成|规范成)?(?:Unicode ?)?NFC(?:格式|规范化|归一化|标准化|处理|形式)?",
    "width": r"(?:把|将)?全角(?:英数|字母和数字|字符|英文字母和数字)?(?:换|转|改|变|转换)(?:为|成)?半角(?:字符)?",
    "simplified": r"(?:把|将)?繁(?:体字|体中文|体)?(?:换|转|改|变|转换)(?:为|成)?简(?:体中文|体字|体)?",
    "lines": r"(?:各行|按行|整行|逐行|每行)?(?:去重|去掉重复行|删除重复行|移除重复行|删去重复行|相同行只保留一次)(?:，保留首次出现的行|，保序|，保持原顺序)?",
    "han": r"(?:只|仅)(?:保留|留下|提取|留|要|取出|输出)(?:所有|全部)?(?:汉字|中文汉字)",
}
TRAD = "圖書館開門風雲學習歡讀愛貓車馬鳥島綠紅樹臺燈準備歸還萬畫線長華見來們稱號數據資區東葉與紙龍魚橋聲傳說尋舊夢電腦點筆時鐘貝錢語課轉換體實驗記錄樂為運動遠過禮迎行料"
SIMP = "图书馆开门风云学习欢读爱猫车马鸟岛绿红树台灯准备归还万画线长华见来们称号数据资区东叶与纸龙鱼桥声传说寻旧梦电脑点笔时钟贝钱语课转换体实验记录乐为运动远过礼迎行料"
TABLE = str.maketrans(TRAD, SIMP)
MARK = "\n原文："


def parse(request):
    instruction, separator, text = request.partition(MARK)
    if not separator:
        match = re.fullmatch(
            r"(?:请)?(?:把|将) (.+) (复制给我|原样返回|转为大写|改成小写)[。！]?",
            request,
        )
        if not match:
            raise ValueError("请明确操作，并在换行后的「原文：」之后提供完整文本。")
        text, instruction = match.groups()
    if not text:
        raise ValueError("请提供原文。")
    inst = re.sub(
        r"^(麻烦你|麻烦|请你|请|帮我|劳驾|能否帮我|能不能|帮忙|烦请|我想让你|能帮我|替我|请帮我|给我)+",
        "",
        instruction.strip(),
    )
    inst = re.sub(r"(?:吧|一下|就行|即可|可以吗|好吗|就好|给我)?[。！？!?]?$", "", inst)
    inst = re.sub(r"^(首先|先)", "", inst)
    inst = re.sub(r"(?:，只返回结果|，返回处理结果|后原样发回|，只给结果)$", "", inst)
    ops = []
    for step in re.split("，再|，然后|，最后|后再", inst):
        matches = [op for op, pattern in RULES.items() if re.fullmatch(pattern, step)]
        if len(matches) != 1:
            raise ValueError("操作不明确或超出执行范围，请确认要做的改动。")
        op = matches[0]
        if (
            op == "width"
            and ("英数" in step or "字母和数字" in step)
            and re.search("[　！-／：-＠［-｀｛-～]", text)
        ):
            op = "width_alnum"
        ops.append(op)
    if not 1 <= len(ops) <= 3:
        raise ValueError("请分步处理。")
    return ops, text


def apply(ops, text):
    for op in ops:
        if op == "copy":
            pass
        elif op == "upper":
            text = re.sub("[a-z]", lambda m: m[0].upper(), text)
        elif op == "lower":
            text = re.sub("[A-Z]", lambda m: m[0].lower(), text)
        elif op == "digits":
            text = re.sub("[^0-9]", "", text)
        elif op == "drop_digits":
            text = re.sub("[0-9]", "", text)
        elif op == "spaces":
            text = text.replace(" ", "")
        elif op == "reverse":
            text = "".join(reversed(regex.findall(r"\X", text)))
        elif op == "nfc":
            text = unicodedata.normalize("NFC", text)
        elif op == "width_alnum":
            text = re.sub("[０-９Ａ-Ｚａ-ｚ]", lambda m: chr(ord(m[0]) - 65248), text)
        elif op == "width":
            text = "".join(
                chr(ord(c) - 65248) if "！" <= c <= "～" else " " if c == "　" else c
                for c in text
            )
        elif op == "simplified":
            if any(regex.fullmatch(r"\p{Han}", c) and c not in TRAD for c in text):
                raise ValueError("有字超出受支持的繁简字表，请使用完整转换词典。")
            text = text.translate(TABLE)
        elif op == "lines":
            text = "\n".join(dict.fromkeys(text.split("\n")))
        elif op == "han":
            text = "".join(regex.findall(r"\p{Han}", text))
        else:
            raise ValueError("未知操作")
    return text


def answer(request):
    return apply(*parse(request))


if __name__ == "__main__":
    import sys

    sys.stdout.buffer.write(answer(sys.stdin.buffer.read().decode()).encode())
