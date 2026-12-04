"""Chinese corpus signals. All matches are observations on unmodified text."""

from collections import Counter
from itertools import zip_longest
import re
import unicodedata

import regex

from data.base.prepare_base_dialogue import CODE_SPANS
from nanochat.text import normalize_nfc_whitespace_key


HAN = regex.compile(r"\p{Script=Han}")
EXTENDED_HAN = regex.compile(r"[\p{Script=Han}&&[^\u4e00-\u9fff\u3005-\u3007]]", regex.V1)
WEB_SIGNALS = {
    "marketing_phrase": r"(?:加|添加)(?:微信|微[信讯]|客服).{0,12}(?:领取|优惠|返现)|扫码(?:领|领取|购买)",
    "traffic_prompt": r"点击(?:链接|此处|下方).{0,8}(?:查看|了解|阅读|下载)|关注公众号",
    "social_markup": r"(?<![\w@])@[\w\u3400-\u9fff]{2,32}|#[^#\r\n]{2,40}#",
    "login_prompt": r"(?:登录|登入|注册)后(?:查看|阅读|继续)",
    "expand_prompt": r"展开全文|显示全部|阅读全文",
    "attachment_placeholder": r"\[(?:图片|视频|语音|附件|表情)\]|【(?:图片|视频|语音|附件)】",
    "keyboard_sequence": r"(?i)^\s*(?:asdfghjkl|qwertyuiop|123qweasd)[!！.\s]*$",
    "web_script_markup": r"(?i)<(?:script|style)(?:\s|>)",
    "web_error": r"(?im)^\s*(?:404\s+not found|403\s+forbidden|500\s+internal server error|502\s+bad gateway)\b",
    "placeholder": r"(?i)^\s*(?:TODO|NULL|待填写|待补充)[.。!\s]*$",
    "attribution_boilerplate": r"内容(?:来自|来源于)网络|如有侵权.*(?:联系|删除)|侵权请联系",
    "mojibake_hint": r"锟斤拷|(?:Ã.|Â.|ä[½¸]|å[¥­]){2,}|ä½.{0,2}å¥",
    "literal_escape": r"\\(?:[nrt](?![A-Za-z])|u[0-9a-fA-F]{4}|U[0-9a-fA-F]{8})",
    "html_entity": r"&(?:#[0-9]+|#[xX][0-9A-Fa-f]+|[A-Za-z][A-Za-z0-9]{1,30});",
    "spaced_han": r"(?:[\u3400-\u9fff][ \u3000]){3,}[\u3400-\u9fff]",
    "role_marker_in_body": r"(?im)^\s*(?:user|assistant|system|用户|助手|系统)[：:]",
    "incomplete_ending_hint": r"(?:……|\.{3,})\s*$",
    "time_expression": r"\d{4}年(?:\d{1,2}月)?|(?:今天|昨天|明天|上周|下周)",
    "quantity_expression": r"\d+(?:\.\d+)?\s*(?:元|万元|公斤|千克|公里|厘米|小时|[%％])",
}
WEB_SIGNALS = {label: re.compile(pattern) for label, pattern in WEB_SIGNALS.items()}
PAIRS = dict(zip("（【《「『“‘([{", "）】》」』”’)]}"))
CLOSERS = set(PAIRS.values())
GENERIC_ANSWERS = {"好", "好的", "嗯", "嗯嗯", "哦", "哈哈", "还好", "可以", "知道了", "不知道",
                   "随便吧", "你开心就好", "谢谢", "抱歉", "对不起"}
FORMAT_CHARACTERS = {
    "\u200b": "zero_width_space", "\u200c": "zero_width_non_joiner",
    "\u200d": "zero_width_joiner", "\u2060": "word_joiner",
}


def is_generic_answer(text):
    return text.strip().strip("。！？!?，,.… ").casefold() in GENERIC_ANSWERS


def corpus_signals(content, simplified):
    metrics = Counter()
    for char in content:
        if char in FORMAT_CHARACTERS:
            metrics[FORMAT_CHARACTERS[char]] += 1
        category = unicodedata.category(char)
        if category == "Co":
            metrics["private_use"] += 1
        if category == "Cf":
            metrics["format_character"] += 1
        if char.isascii() and 33 <= ord(char) <= 126:
            metrics["ascii_graphic"] += 1
        elif not char.isascii():
            width = unicodedata.east_asian_width(char)
            if width in ("F", "H"):
                metrics["fullwidth_form" if width == "F" else "halfwidth_form"] += 1
    han = Counter(HAN.findall(content))
    metrics["han_outside_basic_block"] = sum(count for char, count in han.items() if EXTENDED_HAN.fullmatch(char))
    prose = CODE_SPANS.sub(" ", content)
    flags = {label for label, pattern in WEB_SIGNALS.items() if pattern.search(prose)}
    stack = []
    paired = True
    for char in prose:
        if char in PAIRS:
            stack.append(PAIRS[char])
        elif char in CLOSERS and (not stack or stack.pop() != char):
            paired = False
    if stack or not paired:
        flags.add("unbalanced_punctuation")
    nfc = unicodedata.normalize("NFC", content)
    converted = simplified.convert(prose) if han else prose
    for label, before, after in (("nfc", content, nfc),
                                 ("whitespace", nfc, normalize_nfc_whitespace_key(nfc)),
                                 ("simplification", prose, converted)):
        if before != after:
            metrics[label + "_changed_messages"] += 1
            metrics[label + "_differing_positions"] += sum(a != b for a, b in zip_longest(before, after))
    flags.update(label for label in FORMAT_CHARACTERS.values() if metrics[label])
    if metrics["private_use"]:
        flags.add("private_use")
    return metrics, han, flags
