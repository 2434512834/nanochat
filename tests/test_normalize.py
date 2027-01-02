import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from openpyxl import Workbook

from data.manifest import file_info
from data.normalize import main, normalize, run_pipeline
from tasks.lccc import LCCC


def jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@pytest.mark.parametrize("extension", ["json", "jsonl", "csv", "tsv", "txt", "parquet", "xlsx"])
def test_formats_share_the_same_normalization_entrypoint(tmp_path, extension):
    source = tmp_path / f"input.{extension}"
    text = "原始内容"
    if extension == "parquet":
        pq.write_table(pa.table({"text": [text]}), source)
    elif extension == "xlsx":
        book = Workbook()
        book.active.append(["text"])
        book.active.append([text])
        book.save(source)
        book.close()
    else:
        source.write_text({
            "json": json.dumps([{"text": text}]),
            "jsonl": json.dumps({"text": text}) + "\n",
            "csv": f"id,text\n1,{text}\n",
            "tsv": f"id\ttext\n1\t{text}\n",
            "txt": text + "\n",
        }[extension], encoding="utf-8")
    output = tmp_path / "normalized"
    report = normalize(source, output, dataset="sample")
    row, = jsonl(output / "normalized.jsonl")
    assert row["text"] == text
    assert row["dataset_name"] == "sample"
    assert row["source_file"] == str(source.resolve())
    assert row["source_position"] == (2 if extension in ("csv", "tsv", "xlsx") else 1)
    assert report["source"] == file_info(source.resolve())
    assert report["counts"] == {"converted": 1, "errors": 0, "source_errors": 0}
    assert report["outputs"]["normalized.jsonl"] == file_info(output / "normalized.jsonl", name="normalized.jsonl")


def test_minimind_adapters_preserve_dialogue_and_report_bad_source_lines(tmp_path):
    source = tmp_path / "mixed.jsonl"
    dialogue = [{"role": "user", "content": "请计算。"},
                {"role": "assistant", "content": "", "tool_calls": [{"name": "calculator"}]},
                {"role": "tool", "content": "42"},
                {"role": "assistant", "content": "结果是 42。", "reasoning_content": "已核验"}]
    source.write_text(json.dumps({"conversations": dialogue, "origin": "test"}) + '\n{bad}\n{}\n',
                      encoding="utf-8")
    output = tmp_path / "sft"
    report = normalize(source, output, dataset="minimind", adapter="minimind-sft")
    row, = jsonl(output / "normalized.jsonl")
    assert row["messages"][:3] == dialogue[:3]
    assert row["messages"][-1]["content"] == [
        {"type": "reasoning", "text": "已核验"}, {"type": "final", "text": "结果是 42。"},
    ]
    assert row["metadata"] == {"source_fields": {"origin": "test"}, "source_conversations": dialogue}
    assert [item["source_position"] for item in jsonl(output / "errors.jsonl")] == [2, 3]
    assert report["counts"] == {"converted": 1, "errors": 2, "source_errors": 0}
    src = tmp_path / "base.jsonl"
    src.write_text('{"text":"基础文本"}\n', encoding="utf-8")
    assert main([str(src), "--output-dir", str(tmp_path / "base"), "--dataset", "base",
                 "--adapter", "minimind-pretrain"]) == 0


def test_pipeline_cleans_before_splitting_and_keeps_role_bearing_parquet(tmp_path):
    source = tmp_path / "input.jsonl"
    source_rows = [
        {"messages": [{"role": "user", "content": "共享问题"}, {"role": "assistant", "content": answer}]}
        for answer in ("第一种回答。", "第二种回答。")
    ]
    source_rows += [{"text": f"文档条目 {index}"} for index in range(40)]
    source_rows += [source_rows[-1], {"messages": [{"role": "user", "content": "没有答复的问题"}]}]
    source.write_text("".join(json.dumps(row) + "\n" for row in source_rows), encoding="utf-8")
    output = tmp_path / "processed"
    report = normalize(source, output, dataset="demo")
    parquet = run_pipeline(output, report, ratios=(.5, .25, .25))
    assert (output / "audit/manifest.json").is_file()
    assert len(jsonl(output / "clean/0000.quarantine.jsonl")) == 2
    assert sum(entry["rows"] for entry in parquet.values()) == 42
    sft_paths = list((output / "splits/sft").glob("*.jsonl"))
    assert len(sft_paths) == 1
    split = sft_paths[0].stem
    assert [row["source_position"] for row in jsonl(sft_paths[0])] == [1, 2]
    assert len(list((output / "splits/base").glob("*.jsonl"))) == 3
    task = LCCC(Path(output / "parquet/sft"), split)
    assert task.get_example(0)["messages"] == source_rows[0]["messages"]


def test_fatal_reader_error_keeps_receipt_and_blocks_training_publication(tmp_path):
    source = tmp_path / "broken.json"
    source.write_text('[{"text":"完整记录"},', encoding="utf-8")
    output = tmp_path / "processed"
    report = normalize(source, output, dataset="broken")
    assert report["counts"]["source_errors"] == 1
    assert jsonl(output / "errors.jsonl")[-1]["fatal"] is True
    with pytest.raises(ValueError, match="incompletely read"):
        run_pipeline(output, report)
    assert not (output / "parquet").exists()
