"""Extend the existing Chinese development prompts for paired scoring only."""
import json
import sys
from pathlib import Path


def cases():
    for line in Path("eval/zh_capability_dev_v1.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["domain"] == "name_context" and row.get("turn_index"):
            row["subject"] = row["answer"]
        yield dict(row, split="dev", source_id=row["origin"], task=row["domain"], language="zh")
    for domain, prompt, answer, subject in [
        ("copy_length_8", "逐字复制并只输出括号内八个字（松涛入夜明月照溪）", "松涛入夜明月照溪", None),
        ("entity", "把句子中人名写出来。宋澄在桥上等车。", "宋澄", "宋澄"),
        ("rewrite", "把“林茵打开了门”改写成把字句，不加标点。", "林茵把门打开了", "林茵"),
        ("brevity", "用两个字表达“节约时间”，只写答案。", "省时", None),
        ("multi_turn", "第二次约定是几点？只写数字。", "7", None),
        ("long_retrieval", "记录。"*650+"备忘编号是71369。"+"无关记录。"*500+"备忘编号是什么？只写数字。",
         "71369", "71369"),
    ]:
        messages = [{"role": "user", "content": prompt}]
        if domain == "multi_turn":
            messages = [{"role": "user", "content": "初次约在5点，第二次约在7点。"},
                        {"role": "assistant", "content": "记住了。"}] + messages
        yield dict(id="opt-"+domain, split="dev", source_id="optimization-dev", task=domain, domain=domain,
                   language="zh", messages=messages, answer=answer, subject=subject, scoring_rule="literal_v2")


if __name__ == "__main__":
    with open(sys.argv[1], "x", encoding="utf-8") as f:
        for case in cases():
            print(json.dumps(case, ensure_ascii=False), file=f)
