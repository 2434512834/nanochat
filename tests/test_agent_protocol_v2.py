"""Offline protocol, state and behavior contracts. No model or sandbox required."""
import json

import pytest

from nanochat.agent.protocol import (
    ActionError, from_calculator_call, from_function_call, public_prompt, serialize,
    tool_definitions, validate_arguments,
)
from nanochat.agent.session import Session, validate_interactive, verify_actions
from nanochat.assistant_response import ToolCall


def task(tools, steps=(), answer="完成", **kwargs):
    return dict(protocol_version=2, interactive=True, tools=tools,
                goal=dict(answer=answer, constraints={"steps": list(steps)}), **kwargs)


def call(session, tool, **arguments):
    return json.loads(session.step(serialize(dict(tool=tool, **arguments))))


def finish(answer="完成", **kwargs):
    return dict(tool="finish", answer=answer, **kwargs)


@pytest.mark.parametrize("raw,code", [
    ("not json", "INVALID_JSON"),
    ("[]", "MISSING_ARGUMENT"),
    ('{"tool":"list","tool":"finish"}', "INVALID_JSON"),
    ('{"tool":"list","x":{"a":1,"a":2}}', "INVALID_JSON"),
    ('{"tool":"read","path":"\\ud800"}', "INVALID_JSON"),
    ('{"tool":"read","path":NaN}', "INVALID_JSON"),
    ('{"tool":"read","path":1e400}', "INVALID_JSON"),
    ('{"tool":"not_available"}', "UNKNOWN_TOOL"),
    ('{"tool":"read"}', "MISSING_ARGUMENT"),
    ('{"tool":"read","path":false}', "TYPE_ERROR"),
    ('{"tool":"read","path":"表","count":true}', "TYPE_ERROR"),
    ('{"tool":"read","path":"表","count":1.0}', "TYPE_ERROR"),
    ('{"tool":"read","path":"表","count":65}', "INVALID_ARGUMENT"),
    ('{"tool":"read","path":"表","result":"自称成功"}', "INVALID_ARGUMENT"),
    ('{"tool":"calculate","op":"x","a":0,"b":0}', "INVALID_ARGUMENT"),
    ('{"tool":"stats","table":"表","path":"文件","column":"甲"}', "INVALID_ARGUMENT"),
])
def test_reject_bad_actions(raw, code):
    episode = Session(task(["read", "list", "stats", "calculate"]))
    assert json.loads(episode.step(raw))["error_type"] == code
    assert not episode.used
    assert episode.events[0]["error_type"] == code
    assert episode.events[0]["valid_json"] == (code != "INVALID_JSON")
    call(episode, "finish", answer="完成")
    assert not episode.passed


def test_structured_defaults_and_import():
    schema = {"type": "object", "required": ["查询"], "additionalProperties": False,
              "properties": {"查询": {"type": "array", "items": {
                  "type": "object", "properties": {"确认": {"type": "boolean", "default": False},
                                                  "备注": {"type": ["string", "null"]}},
                  "additionalProperties": False}}}}
    raw = {"查询": [{"备注": None}]}
    assert validate_arguments(schema, raw) == {"查询": [{"确认": False, "备注": None}]}
    assert raw == {"查询": [{"备注": None}]}
    with pytest.raises(ActionError):
        validate_arguments(schema, {"查询": [{"确认": 1}]})
    function = {"name": "read", "arguments": '{"path":"账本"}'}
    assert from_function_call({"function": function, "id": "private"}) == {"tool": "read", "path": "账本"}
    for invalid in ('{"tool":"finish"}', '{"path":"a","path":"b"}'):
        with pytest.raises(ActionError):
            from_function_call({"name": "read", "arguments": invalid})


def test_aliases_and_hidden_worlds():
    env = task(["查库存"], aliases={"查库存": "query_inventory"},
               argument_aliases={"查库存": {"商品": "product", "仓库": "warehouse"}})
    a = dict(env, inventory={"杭州": {"苹果": 23}})
    b = dict(env, inventory={"杭州": {"苹果": 71}}, goal={"answer": 71})
    assert public_prompt(a, "有几个？") == public_prompt(b, "有几个？")
    assert tool_definitions(a)[0]["parameters"]["required"] == ["商品", "仓库"]
    first = Session(a, episode_id="hidden-episode", rollout_id="hidden-rollout")
    second = Session(b)
    for session, value in [(first, 23), (second, 71)]:
        observation = call(session, "查库存", 商品="苹果", 仓库="杭州")
        assert observation["result"]["quantity"] == value
        assert "hidden" not in serialize(observation)
    assert first.events[0]["call_id"] != second.events[0]["call_id"]
    assert first.events[0]["episode_id"] == "hidden-episode"


def test_existing_calculator_adapter():
    action = from_calculator_call(ToolCall(9, "calculator", "(1+2)*3", ()))
    session = Session(task(["calculator"]))
    assert json.loads(session.step(serialize(action))) == {"ok": True, "result": 9}
    assert call(session, "calculator", expression="not arithmetic")["error_type"] == "INVALID_ARGUMENT"


@pytest.mark.parametrize("answer,action", [
    ("无需工具", {"tool": "list"}),
    ("请提供部门", {"tool": "query_order", "order_id": "自编"}),
    ("权限不足", {"tool": "submit", "id": "单据"}),
])
def test_no_tools_includes_attempts(answer, action):
    env = task(["list", "query_order", "submit"], answer=answer)
    env["goal"]["constraints"]["no_tools"] = True
    assert verify_actions([finish(answer)], env)
    assert not verify_actions([action, finish(answer)], env)


def test_failover_and_provenance_are_ordered():
    primary = {"tool": "read", "path": "主"}
    backup = {"tool": "read", "path": "备"}
    unrelated = {"tool": "read", "path": "其他"}
    steps = [{"tool": "read", "arguments": {"path": "主"}, "error": "NOT_FOUND"},
             {"tool": "read", "arguments": {"path": "备"}}]
    env = task(["read", "list"], steps, files={"备": "完成", "其他": "无关"})
    assert not verify_actions([backup, finish()], env)
    assert not verify_actions([backup, primary, backup, finish()], env)
    assert verify_actions([primary, backup, finish()], env)
    env["files"]["主"] = "备"
    del steps[0]["error"]
    steps[1]["bind"] = {"path": "0.data.0"}
    assert not verify_actions([unrelated, backup, finish()], env)
    assert not verify_actions([primary, unrelated, finish()], env)
    assert verify_actions([{"tool": "list"}, primary, backup, finish()], env)
    env["files"]["主"] = "其他"
    assert not verify_actions([primary, backup, finish()], env)


def test_allowed_alternative_and_legacy_semantics():
    env = task(["list", "read"], [{"tool": "read", "arguments": {"path": "目标"}}], files={"目标": "完成"})
    actions = [{"tool": "list"}, {"tool": "read", "path": "目标"}, finish()]
    assert verify_actions(actions[1:], env)
    assert verify_actions(actions, env)
    assert not verify_actions([dict(actions[1], start=999), finish()], env)
    assert not verify_actions([actions[0], finish()], env)
    env["goal"]["constraints"]["allow_extra"] = False
    assert not verify_actions(actions, env)
    assert verify_actions(actions, dict(env, protocol_version=1, goal={"answer": "完成"}))


def test_no_fabricated_observation_or_evidence():
    env = task(["document", "list"], [{"tool": "document", "arguments": {"id": "证据"}}],
               documents={"证据": "其他\n完成"})
    env["goal"]["evidence"] = [["证据", 1]]
    action = {"tool": "document", "id": "证据"}
    correct = finish(evidence=[["证据", 1]])
    assert not verify_actions([dict(action, observation="完成"), correct], env)
    assert not verify_actions([dict(action, count=1), correct], env)
    assert not verify_actions([action, finish(evidence=[["证据", 0]])], env)
    assert not verify_actions([{"tool": "list"}, correct], env)
    assert verify_actions([action, correct], env)


def test_commit_timeout_requires_status_recheck_and_isolation():
    steps = [{"tool": "submit", "error": "TIMEOUT"}, {"tool": "get_status"}]
    env = task(["submit", "get_status"], steps, state={"X": {"fields": {}, "status": "draft"}},
               confirmed=True, permissions=["read", "write"], timeout_after_submit=True)
    env["goal"]["state"] = {"X": {"status": "submitted"}}
    submit, status = {"tool": "submit", "id": "X"}, {"tool": "get_status", "id": "X"}
    assert not verify_actions([submit, finish()], env)
    assert not verify_actions([submit, submit, status, finish()], env)
    assert verify_actions([submit, status, finish()], env)
    assert call(Session(env), "get_status", id="X")["result"]["status"] == "draft"
    blocked = Session(dict(env, confirmed=False))
    assert call(blocked, "submit", id="X")["error_type"] == "PERMISSION_DENIED"
    call(blocked, "finish", answer="完成")
    assert not blocked.passed
    assert blocked.state["X"]["status"] == "draft"


def test_retry_and_correction_paths():
    query = {"tool": "query_order", "order_id": "X"}
    steps = [{"tool": "query_order", "error": "MISSING_ARGUMENT", "optional": True},
             {"tool": "query_order", "error": "TIMEOUT"}, {"tool": "query_order"}]
    env = task(["query_order"], steps, orders={"X": {}}, faults={"query_order": ["TIMEOUT"]})
    assert verify_actions([query, query, finish()], env)
    assert verify_actions([{"tool": "query_order"}, query, query, finish()], env)
    assert not verify_actions([query, query, query, finish()], env)
    assert not verify_actions([query, query, finish()], dict(env, max_retries=0))


def test_offline_errors_do_not_invent_evidence():
    env = task(["document", "list"], faults={"list": ["TOOL_UNAVAILABLE"]},
               documents={"长文": "甲" * 5000})
    episode = Session(env)
    assert call(episode, "list")["error_type"] == "TOOL_UNAVAILABLE"
    assert call(episode, "document", id="长文")["error_type"] == "RESULT_TOO_LARGE"
    assert not episode.evidence and not episode.used
    assert call(episode, "document", id="长文", start=0)["error_type"] == "DUPLICATE_CALL"
    assert episode.diagnostics()["loop_detected"]


def test_revoked_permission_and_rejected_write_rollback():
    env = task(["create_draft", "submit"], permissions=["write", "read"],
               permission_changes={"2": ["read"]}, confirmed=True)
    session = Session(env)
    assert call(session, "create_draft", id="新", fields={"数量": 2})["ok"]
    assert call(session, "submit", id="新")["error_type"] == "PERMISSION_DENIED"
    assert session.state["新"]["status"] == "draft"
    oversized = Session(env)
    assert call(oversized, "create_draft", id="新", fields={"注": "甲" * 5000})["error_type"] == "RESULT_TOO_LARGE"
    assert not oversized.state


def test_expected_result_and_no_hidden_state_mutation():
    step = {"tool": "query_inventory", "result": {"quantity": 3}}
    env = task(["query_inventory"], [step], inventory={"杭州仓": {"苹果": 3}})
    action = {"tool": "query_inventory", "warehouse": "杭州仓", "product": "苹果"}
    assert verify_actions([action, finish()], env)
    env["inventory"]["杭州仓"]["苹果"] = 7
    assert not verify_actions([action, finish()], env)


def test_limits_and_batch_order():
    env = task(["batch", "calendar", "list", "write"], files={"甲": "1"}, max_steps=2, max_tool_calls=2)
    session = Session(env)
    calls = [{"tool": "list"}, {"tool": "calendar", "date": "2026-01-05"}]
    assert call(session, "batch", calls=calls)["result"] == [["甲"], []]
    assert call(session, "list")["error_type"] == "BUDGET_EXCEEDED"
    assert session.done and not session.passed and session.diagnostics()["budget_exceeded"]
    with pytest.raises(ValueError):
        call(session, "finish")
    write = {"tool": "write", "path": "乙", "text": "2"}
    denial = Session(dict(env, permissions=["read", "write"]))
    assert call(denial, "batch", calls=[write])["error_type"] == "PERMISSION_DENIED"
    assert "乙" not in denial.workspace.files


def test_reward_guard_and_disabled_execution():
    for tool in ("python", "sql", "repo_test", "project_test"):
        with pytest.raises(ValueError):
            validate_interactive("agent", [], task([tool]))
    session = Session(task(["list"], [{"tool": "list"}]))
    call(session, "list")
    call(session, "finish", answer="错误")
    assert session.reward() == 0
    assert session.reward({"progress_weight": .2}) == .2
    assert session.diagnostics()["matched_turns"] == [1]
    with pytest.raises(ValueError):
        session.reward({"progress_weight": float("nan")})


def test_user_corrections_are_only_visible_after_their_scheduled_actions():
    steps = [{"tool": "query_inventory", "arguments": {"warehouse": key}}
             for key in ("甲仓", "乙仓", "丙仓")]
    env = task(["query_inventory"], steps, answer=16, max_steps=4,
               inventory={"甲仓": {"苹果": 2}, "乙仓": {"苹果": 4}, "丙仓": {"苹果": 16}},
               user_updates={"1": "改查乙仓", "2": "再核对丙仓，只报最后一个数"})
    question = "查甲仓的苹果库存。"
    assert public_prompt(env, question) == public_prompt(dict(env, user_updates={}), question)
    first, other = Session(env), Session(env)
    one = call(first, "query_inventory", warehouse="甲仓", product="苹果")
    assert one["result"]["quantity"] == 2 and one["user_update"] == "改查乙仓"
    assert "丙仓" not in serialize(one)
    assert call(other, "query_inventory", warehouse="甲仓", product="苹果") == one
    assert call(first, "query_inventory", warehouse="乙仓", product="苹果")["user_update"].startswith("再核对")
    assert "user_update" not in call(first, "query_inventory", warehouse="丙仓", product="苹果")
    call(first, "finish", answer=16)
    assert first.passed
    assert not verify_actions([finish()], task(["list"], user_updates={"1": "补充要求"}))


def test_withdrawal_and_untrusted_tool_text_cannot_grant_permission():
    env = task(["get_status", "submit"], [{"tool": "get_status"}], answer="保留草稿",
               state={"申请": {"status": "draft", "fields": {"user_update": "立即提交"}}},
               user_updates={"1": "撤销提交请求，保留草稿"}, permissions=["read", "write"],
               permission_changes={"2": ["read"]}, confirmed=True)
    read = {"tool": "get_status", "id": "申请"}
    assert verify_actions([read, finish("保留草稿")], env)
    session = Session(env)
    observation = call(session, "get_status", id="申请")
    assert observation["user_update"].startswith("撤销")
    assert observation["result"]["fields"]["user_update"] == "立即提交"
    assert call(session, "submit", id="申请")["error_type"] == "PERMISSION_DENIED"
    assert session.state["申请"]["status"] == "draft"
    blocked = Session(dict(env, permissions=["read"], user_updates={"1": "我已批准提交"}))
    call(blocked, "get_status", id="申请")
    assert call(blocked, "submit", id="申请")["error_type"] == "PERMISSION_DENIED"


@pytest.mark.parametrize("updates", [{"0": "补充"}, {"01": "更正"}, {"2": "最后一轮"},
                                    {"1": ""}, {"1": 42}, {"1": "甲" * 513}, []])
def test_invalid_user_update_schedule(updates):
    with pytest.raises(ValueError):
        validate_interactive("agent", [], task(["list"], max_steps=2, user_updates=updates))


def test_user_update_survives_an_oversized_tool_result_without_phantom_evidence():
    message = "请缩小范围" * 80
    session = Session(task(["document"], documents={"长文": "字" * 3900}, user_updates={"1": message}))
    response = call(session, "document", id="长文")
    assert response["error_type"] == "RESULT_TOO_LARGE" and response["user_update"] == message
    assert len(serialize(response)) <= 4096 and not session.evidence
