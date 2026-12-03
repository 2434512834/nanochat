"""List and download sources from 中文大模型数据集整理_核验版.xlsx."""

from __future__ import annotations

import argparse
import json
import os
import sys
from http.client import HTTPException
from pathlib import Path

from data.acquisition import download_workbook_datasets as workbook


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--row", type=int, action="append", help="Excel row number, repeatable")
    parser.add_argument("--source", type=int, help="Download this 1-based source for one row")
    parser.add_argument("--output-dir", type=Path, help="Required when downloading")
    parser.add_argument("--workers", type=int, default=4, help="Parallel Hugging Face downloads")
    parser.add_argument("--timeout", type=float, default=120, help="Network timeout in seconds")
    args = parser.parse_args(argv)

    catalog = json.loads(workbook.CATALOG.read_text(encoding="utf-8"))["datasets"]
    by_row = {entry["row"]: entry for entry in catalog}
    selected = list(dict.fromkeys(args.row or by_row))
    if unknown := set(selected) - by_row.keys():
        parser.error(f"未知的 Excel 行号 {', '.join(map(str, sorted(unknown)))}")
    if args.workers < 1 or not 0 < args.timeout < float("inf"):
        parser.error("--workers 和 --timeout 必须大于零")

    if args.source is None:
        for number in selected:
            entry = by_row[number]
            print(f"{number}  {entry['name']}  [{entry['workbook_status']}]")
            if not entry["sources"]:
                print("    暂无下载来源")
            for index, source in enumerate(entry["sources"], 1):
                label = workbook.source_label(source)
                revision = source.get("revision")
                print(f"    {index}. {label}" + (f" @ {revision}" if revision else ""))
                if pattern := source.get("pattern"):
                    print(f"       文件筛选 {pattern}")
            if notes := entry.get("notes"):
                print(f"    {notes}")
            if args.row:
                for link in dict.fromkeys(entry["workbook_links"]):
                    print(f"    {link}")
        return 0

    if not args.row or len(selected) != 1 or args.output_dir is None:
        parser.error("下载时须指定一个 --row、一个 --source 和 --output-dir")
    row = by_row[selected[0]]
    if not 1 <= args.source <= len(row["sources"]):
        parser.error("该行没有指定序号的下载来源")
    source = row["sources"][args.source - 1]
    output = args.output_dir.resolve() / f"row-{row['row']:03d}-source-{args.source}"
    print(f"下载 {row['name']} [{source['relation']}] 到 {output}", flush=True)
    try:
        result = workbook.download_full(
            source, output, args.timeout, os.environ.get("HF_TOKEN"), args.workers
        )
    except (OSError, ValueError, KeyError, HTTPException) as exc:
        print(f"下载失败：{workbook.error_text(exc)}", file=sys.stderr)
        return 1
    if result == 0:
        print(f"下载完成：{output}")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
