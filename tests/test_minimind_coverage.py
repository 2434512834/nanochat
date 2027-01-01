import json

from data.parquet.quality import raw_hash, sha256_file
from nanochat.training_routes.admission import prompt_key
from scripts.prepare_minimind import prepare
from tests.test_review_candidates import TOK


def test_tool_menu_and_finish_do_not_qualify_as_an_executed_episode(tmp_path):
    def question(prefix, validation):
        return next(text for i in range(100) if (
            int(raw_hash([42, prompt_key(text := f"{prefix} {i}").hex()]), 16) % 10000 < 5000
        ) == validation)

    name = "calculate_math"
    parameters = {"type": "object", "properties": {"expression": {"type": "string"}},
                  "required": ["expression"], "additionalProperties": False}
    menu = {"role": "system", "content": None, "tools": [{"function": {"name": name, "parameters": parameters}}]}
    call = {"role": "assistant", "content": "", "tool_calls": [
        {"function": {"name": name, "arguments": {"expression": "6*7"}}},
    ]}
    observation = {"role": "tool", "name": name, "content": '{"result":42}'}
    reply = {"role": "assistant", "content": "42"}
    rows = [
        {"conversations": [menu, {"role": "user", "content": question("calculate", False)}, call, observation, reply]},
        {"conversations": [menu, {"role": "user", "content": question("direct reply", False)}, reply]},
        {"conversations": [{"role": "user", "content": question("validation", True)}, reply]},
    ]
    source = tmp_path / "sft_t2t_mini.jsonl"
    source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    report = prepare(source, tmp_path / "out", sha256_file(source), tokenizer=TOK,
                     context=2048, dev_permyriad=5000)
    tools = report["coverage"]["train"]["tools"]
    assert tools["rows"] == tools["tool_menu_rows"] == 2
    assert tools["finish_only_tool_rows"] == 1
    assert tools["accepted_tool_calls"] == tools["accepted_tool_observations"] == 1
    assert tools["complete_tool_episodes"] == tools["executable_tool_episodes"] == 1
