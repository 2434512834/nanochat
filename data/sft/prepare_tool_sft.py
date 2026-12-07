"""Convert tool-use episodes into ordinary SFT JSONL with masked tool results."""

import argparse

from nanochat.post_training.sft_records import normalize_record
from nanochat.protocol.tool_calls import render_tool_call, tool_result_message
from nanochat.report_artifacts import records_to_jsonl
from tasks.eval_artifacts import atomic_write_text, ensure_distinct_paths, parse_jsonl_bytes, stable_file_snapshot


def build_record(row, *, source):
    if not isinstance(row, dict):
        raise ValueError(f"{source}: expected an object")
    identifier, messages, calls, final = (
        row.get("conversation_id"), row.get("messages"), row.get("expected_tool_calls"),
        row.get("final_answer"),
    )
    if not isinstance(identifier, str) or not identifier.strip():
        raise ValueError(f"{source}: conversation_id must be non-empty")
    if not isinstance(messages, list) or not messages:
        raise ValueError(f"{source}: messages must be non-empty")
    if not isinstance(calls, list) or not isinstance(final, str) or not final.strip():
        raise ValueError(f"{source}: expected_tool_calls and final_answer are required")
    transcript = list(messages)
    for call in calls:
        if not isinstance(call, dict) or set(call) != {"id", "name", "arguments", "ok", "result"}:
            raise ValueError(f"{source}: invalid tool episode fields")
        request = {key: call[key] for key in ("id", "name", "arguments")}
        transcript.append({"role": "assistant", "content": render_tool_call(request)})
        transcript.append(tool_result_message(call["id"], ok=call["ok"], result=call["result"]))
    transcript.append({"role": "assistant", "content": final})
    record = normalize_record({
        "messages": transcript,
        "sft_options": {"source": "tool_use_v1", "truncation": "error"},
    }, source=source)
    record["metadata"] = {"id": identifier}
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    ensure_distinct_paths({"input": args.input, "output": args.output})
    data, identity = stable_file_snapshot(args.input)
    records = []
    ids = set()
    for line, row in parse_jsonl_bytes(data, source=args.input):
        record = build_record(row, source=f"{args.input}:{line}")
        identifier = record["metadata"]["id"]
        if identifier in ids:
            raise ValueError(f"duplicate conversation ID {identifier}")
        ids.add(identifier)
        record["metadata"]["source_sha256"] = identity["sha256"]
        records.append(record)
    if not records:
        raise ValueError("no tool-use episodes supplied")
    atomic_write_text(args.output, records_to_jsonl(records))


if __name__ == "__main__":
    main()
