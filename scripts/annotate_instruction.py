"""在本地逐条填写原始输入、理解和最终答案，保存为 ISN 训练 JSONL。"""

import argparse
import json
from pathlib import Path

from filelock import FileLock

from nanochat.reasoning.instruction_normalization import validate_annotation


def append_annotation(path, row):
    validate_annotation(row)
    data = (json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n").encode("utf8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(path) + ".lock"), path.open("a+b") as stream:
        if stream.tell():
            stream.seek(-1, 2)
            if stream.read(1) != b"\n":
                data = b"\n" + data
        stream.write(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jsonl", type=Path)
    path = parser.parse_args().jsonl
    while True:
        try:
            question = input("原始输入（回车结束）：")
            if not question:
                return
            row = dict(input=question, understanding=input("你的理解："), answer=input("最终答案："))
        except (EOFError, KeyboardInterrupt):
            return
        try:
            append_annotation(path, row)
        except ValueError as error:
            print(error)
        else:
            print(f"已保存到 {path}")


if __name__ == "__main__":
    main()
