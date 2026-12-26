"""Run a bounded, offline CPU pytest suite and publish Agent smoke evidence."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from nanochat.agent.inference import report_file
from nanochat.training_routes.admission import read_jsonl_snapshot


ROOT = Path(__file__).resolve().parents[1]
CASES = (
    "tests/test_agent_protocol_v2.py",
    "tests/test_agent_phase12.py::test_extended_views",
    "tests/test_agent_phase12.py::test_dev_only_and_formal_recipes",
    "tests/test_agent_phase12.py::test_free_prefetch_exact[cpu]",
    "tests/test_agent_dataset.py",
    "tests/test_agent_evaluation.py",
    "tests/test_agent_training.py",
    "tests/test_agent_smoke_reporting.py",
    "tests/test_chat_cli.py",
    "tests/test_chat_protocol.py::test_protocol_binding_refuses_legacy_exact_resume_and_partial_records",
    "tests/test_engine.py::test_tool_output_is_complete_and_counts_toward_generation_budget",
    "tests/test_engine.py::test_tool_failure_does_not_inject_output_or_stop_generation",
    "tests/test_checkpoint_manager.py::test_checkpoints_share_snapshot_and_transfer_between_stages",
    "tests/test_training_cycle.py::test_agent_sampling",
    "tests/test_launch_text.py::test_gpu_profile_names_match_across_grid_and_curriculum",
)
STAGES = {"sft": "distill", "dpo": "dpo", "controlled": "rlvr", "free": "rlvr"}
METHODS = {
    "test_agent_real_sft_resume": "微型 Dense SFT 与续训",
    "test_agent_real_dpo": "微型 Dense DPO",
    "test_agent_controlled_policy_update": "受控策略与奖励",
    "test_agent_free_generation": "微型 Dense 自由生成",
    "test_real_dense_generation_counts_incomplete_outputs_and_context": "微型 Dense 解码边界",
    "test_reference_families": "参考轨迹回放",
    "test_counterfactual_pairs": "反事实与可见输入",
}


# Loaded only as a pytest plugin in the isolated worker. Flush each outcome
# independently so a timeout cannot turn an incomplete suite into a success.
def _event(**fields):
    with Path(os.environ["NANOCHAT_AGENT_SMOKE_LOG"]).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(fields, ensure_ascii=False, allow_nan=False) + "\n")


def pytest_sessionstart(session):
    from nanochat.agent.inference import offline
    offline()


def pytest_collection_finish(session):
    _event(collected=[item.nodeid for item in session.items])


def pytest_collectreport(report):
    if report.failed or report.skipped:
        _event(node=report.nodeid, when="collect", outcome=report.outcome, seconds=0.,
               reason=str(report.longrepr)[-4000:])


def pytest_runtest_logreport(report):
    _event(node=report.nodeid, when=report.when, outcome=report.outcome, seconds=report.duration,
           reason=str(report.longrepr)[-4000:] if report.longrepr else "",
           expected_failure=hasattr(report, "wasxfail"))


def _outcomes(events):
    records = defaultdict(list)
    for event in events:
        if "collected" in event:
            for name in event["collected"]:
                records[name]
        else:
            records[event["node"]].append(event)
    results = []
    for node, phases in records.items():
        failed = [p for p in phases if p["outcome"] == "failed"]
        if failed:
            status = "FAIL" if any(p["when"] == "call" for p in failed) else "BLOCKED"
        elif any(p["outcome"] == "skipped" or p.get("expected_failure") for p in phases):
            status = "SKIPPED"
        elif [(p["when"], p["outcome"]) for p in phases] == [
                ("setup", "passed"), ("call", "passed"), ("teardown", "passed")]:
            status = "PASS"
        else:
            status = "BLOCKED"
        reason = "\n".join(p["reason"] for p in phases if p["reason"])
        test = node.split("::")[-1].split("[")[0]
        results.append(dict(node=node, status=status, seconds=sum(p["seconds"] for p in phases),
                            method=METHODS.get(test, "离线 pytest"), needs_formal_validation=True,
                            reason=reason or ("" if status == "PASS" else "执行中断或未完成")))
    return results


def _evidence(directory):
    from nanochat.agent.evaluation import update_report
    checks = {}
    paths = {path.name for path in directory.glob("evidence*.jsonl")}
    for name in sorted(paths | {f"evidence_{stage}.jsonl" for stage in STAGES}):
        path = directory / name
        key = path.stem.removeprefix("evidence_")
        if name not in paths:
            checks[name] = dict(status="BLOCKED", reason="缺少训练记录")
            continue
        raw = path.read_bytes()
        try:
            report = update_report(read_jsonl_snapshot(raw, path))
            if key in STAGES and report["stage"] != STAGES[key]:
                raise ValueError("Unexpected training stage")
            if report["passed"] == report["total"]:
                status, reason = "PASS", ""
            elif key == "free" and all(
                    record["optimizer_steps"] == 0 and record.get("reason") == "constant_rewards"
                    and record.get("nonconstant_reward_groups") == 0 and record.get("rollouts")
                    for record in (case["record"] for case in report["cases"])):
                status, reason = "SKIPPED", "未发生策略更新，生成结果与原因见记录"
            else:
                status, reason = "FAIL", "存在无效更新记录"
            checks[name] = dict(status=status, reason=reason, report=report)
        except (ValueError, KeyError, TypeError, OverflowError) as exc:
            checks[name] = dict(status="BLOCKED", reason=f"训练记录无效，{exc}")
        checks[name]["sha256"] = hashlib.sha256(raw).hexdigest()
    return checks


def _run(directory, timeout):
    env = os.environ | dict(NANOCHAT_OFFLINE="1", NANOCHAT_DENY_EXTERNAL="1", CUDA_VISIBLE_DEVICES="",
                            OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", WANDB_MODE="disabled",
                            PYTEST_ADDOPTS="", PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", PYTHONHASHSEED="42",
                            NANOCHAT_AGENT_SMOKE_DIR=str(directory / "evidence"),
                            NANOCHAT_AGENT_SMOKE_LOG=str(directory / "events.jsonl"))
    cmd = [sys.executable, "-m", "pytest", "-q", "-p", "scripts.agent_smoke", *CASES]
    with (directory / "pytest.log").open("xb") as log:
        worker = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                  start_new_session=True)
        try:
            return worker.wait(timeout=timeout), False
        except subprocess.TimeoutExpired:
            return None, True
        finally:
            if worker.poll() is None:
                try:
                    os.killpg(worker.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                worker.wait()


def _markdown(report, checks):
    lines = ["# Agent 离线轻量验证", "", f"工程测试 **{report['test_status']}**，"
             f"自由生成策略更新 **{report['training']['evidence_free.jsonl']}**，"
             f"综合验收 **{report['status']}**。"
             f"运行 {report['seconds']:.2f} 秒，统计单位为 pytest 用例，含参数化实例。",
             "", "| 项目 | 总数 | 通过 | 失败 | 跳过 | 阻塞 | 秒 | 方法 | 仍需正式验证 |",
             "|---|---:|---:|---:|---:|---:|---:|---|---|"]
    groups = defaultdict(list)
    for result in report["tests"]:
        groups[(result["node"].split("::")[0], result["method"])].append(result)
    for (name, method), items in groups.items():
        counts = Counter(item["status"] for item in items)
        lines.append(f"| {name} | {len(items)} | {counts['PASS']} | {counts['FAIL']} | "
                     f"{counts['SKIPPED']} | {counts['BLOCKED']} | {sum(i['seconds'] for i in items):.2f} "
                     f"| {method} | 是 |")
    lines.extend(["", "## 更新证据", ""])
    for name, check in checks.items():
        lines.append(f"- {name} {check['status']} {check['reason']}")
    lines.extend(["", "## 异常及未执行原因", ""])
    if report["worker_issue"]:
        lines.append("- " + report["worker_issue"])
    for result in report["tests"]:
        if result["status"] != "PASS":
            reason = result["reason"].splitlines()[-1][:300]
            lines.append(f"- {result['node']} {result['status']} {reason}")
    lines.extend(["", "模型能力、冻结测试集泛化、真实 13000 词表、GPU 性能、多卡和受限沙箱仍需单独验收。",
                  "原始失败信息见 agent_failure_cases.jsonl 和 pytest.log。"])
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--timeout", type=int, default=300)
    args = parser.parse_args(argv)
    if sys.platform != "linux" or not 1 <= args.timeout <= 300:
        parser.error("Use Linux/WSL and a timeout of 1 to 300 seconds")
    out = args.output_dir.resolve()
    out.mkdir(parents=True)
    (out / "evidence").mkdir()
    started = time.perf_counter()
    code, timed_out = _run(out, args.timeout)
    events = out / "events.jsonl"
    issue = "超过时间预算" if timed_out else ""
    try:
        results = _outcomes(read_jsonl_snapshot(events.read_bytes(), events))
    except (ValueError, OSError) as exc:
        results, issue = [], f"测试记录缺失或不完整，{exc}"
    if not issue and (not results or code not in (0, 1) or
                      (code == 1 and all(r["status"] == "PASS" for r in results))):
        issue = f"pytest 未正常完成，退出码 {code}"
    checks = _evidence(out / "evidence")
    counts = Counter(r["status"] for r in results)
    # A free-generation run may have no reward variation. Correct refusal to
    # update passes the engineering assertion without providing update evidence.
    statuses = set(counts) | {item["status"] for name, item in checks.items()
                              if name != "evidence_free.jsonl" or item["status"] != "SKIPPED"}
    test_status = "FAIL" if "FAIL" in statuses else "BLOCKED" if issue or statuses != {"PASS"} else "PASS"
    status = ("BLOCKED" if test_status == "PASS" and checks["evidence_free.jsonl"]["status"] != "PASS"
              else test_status)
    report = dict(status=status, test_status=test_status, seconds=time.perf_counter() - started, python=sys.version,
                  tests=results, total=len(results), counts={s: counts[s] for s in ("PASS", "FAIL", "SKIPPED", "BLOCKED")},
                  worker_issue=issue, exit_code=code, timeout=args.timeout, selectors=CASES,
                  needs_formal_validation=True, training={k: v["status"] for k, v in checks.items()})
    with report_file(out / "agent_failure_cases.jsonl") as save:
        if issue:
            save(dict(node="pytest", status="BLOCKED", reason=issue))
        for result in results:
            if result["status"] != "PASS":
                save(result)
        for name, item in checks.items():
            if item["status"] != "PASS":
                save(dict(node=name, status=item["status"], reason=item["reason"]))
    with report_file(out / "agent_training_checks.json") as save:
        save(checks)
    (out / "agent_smoke_report.md").write_text(_markdown(report, checks), encoding="utf-8")
    with report_file(out / "agent_smoke_report.json") as save:
        save(report)
    print(json.dumps(dict(status=status, test_status=test_status, counts=report["counts"], output=str(out)),
                     ensure_ascii=False))
    if test_status != "PASS":
        raise SystemExit(1 if test_status == "FAIL" else 2)


if __name__ == "__main__":
    main()
