"""Rebuild the offline study indexes, preserving all human-edited project records."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile


def _publish(path, text):
    if path.is_symlink():
        raise ValueError(f"refusing a linked index {path}")
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf8", delete=False) as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def render(root):
    catalog = json.loads((root / "catalog.json").read_text(encoding="utf8"))
    sources = json.loads((root / "sources.json").read_text(encoding="utf8"))
    counts = Counter()
    queued = []
    review = []
    blocked = []
    table = ["# 研究目录", "", "保留全部版本条目。表内链接仅在 [原始字段](catalog.json) 中存档。"
             "未归档不等于仍维护，时间为本轮观察的默认分支提交日期，模型发布日另核。", "",
             "|编号|项目|研究方向|本轮源码或模型来源|阶段|", "|---:|---|---|---|---|"]
    comparison = ["# 项目对照表", "", "以下分类是针对候选技术的处置，不能当作整体排名或验证成绩。"
                  "详见 [技术表](TECHNIQUE_DATABASE.md) 和各项目的来源边界。", "",
                  "|项目|处置|代码或配置范围|研究结论与下一步|", "|---|---|---|---|"]
    if len(catalog["records"]) != 196 or len(sources["projects"]) != 196:
        raise ValueError("incomplete study catalog")
    for i, (row, source) in enumerate(zip(catalog["records"], sources["projects"], strict=True), 1):
        if i != row["id"] or i != source["id"]:
            raise ValueError(f"wrong row mapping {i}")
        for key in source["own"] + source["linked"]:
            if not re.fullmatch(r"[0-9a-f]{40}", sources["docs"][key]["blob"]):
                raise ValueError(f"invalid source fingerprint {key}")
        name = row["fields"][1]
        record = f"projects/{i:03}.md"
        parts = (root / record).read_text(encoding="utf8").split("\n\n", 5)
        if len(parts) < 5 or parts[0] != f"# {i:03} · {name}":
            raise ValueError(f"incomplete or mismatched project record {record}")
        match = re.fullmatch(r"阶段 (初筛|复核|深审|阻塞) · 处置 ([A-F]) · (.+)", parts[1])
        if not match or match[3] != f"{row['category']} · 原表第 {row['row']} 行":
            raise ValueError(f"invalid metadata in {record}")
        stage, action = match[1], match[2]
        link = f"[{i:03} {name}]({record})"
        if stage in {"阻塞", "深审"} and "## 验收证据" not in (root / record).read_text(encoding="utf8"):
            raise ValueError(f"missing verification evidence in {record}")
        counts[stage] += 1
        if stage == "初筛":
            queued.append(link)
        if stage == "复核":
            review.append(link)
        if stage == "阻塞":
            blocked.append(link)
        table.append(f"|{i}|[{name}]({record})|{row['category']}|{source['label']}|{stage}|")
        summary = parts[4].replace("|", r"\|").replace("\n", " ")
        comparison.append(f"|{link}|{action}|{source['scope']}|{summary}|")
    status = ["# 研究进度", "", "按 Excel 原顺序推进。初筛仅为定位与初步判断，复核表示有专项技术分析。"
              "深审须逐项完成 17 个问题或说明不适用并列出证据。阻塞须记录原因和解除条件。", "",
              f"196 条记录，初筛 {counts['初筛']}，复核 {counts['复核']}，深审 {counts['深审']}，阻塞 {counts['阻塞']}。",
              "", f"下一项为 {(queued or review or ['无可继续条目'])[0]}。",
              "", "已复核的项目在初筛队列处理后继续补齐深审。每项完成后更新独立文件并运行 "
              "\x60python -m scripts.research_progress\x60。该命令不修改项目记录。",
              "", "## 需要补证的阻塞项", "", "、".join(blocked) or "无单独冻结的条目。详情见各项目的证据缺口。",
              "", "[全目录](PROJECT_CATALOG.md) · [处置矩阵](PROJECT_COMPARISON.md) · [试验队列](TECHNIQUE_DATABASE.md)"]
    return {"PROGRESS.md": status, "PROJECT_COMPARISON.md": comparison, "PROJECT_CATALOG.md": table}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("research"))
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    for name, lines in render(args.root).items():
        path = args.root / name
        content = "\n".join(lines) + "\n"
        if args.check:
            if path.read_text(encoding="utf8") != content:
                parser.error(f"stale index {name}")
        else:
            _publish(path, content)


if __name__ == "__main__":
    main()
