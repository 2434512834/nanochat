"""Read-only training evidence snapshots, with a standalone offline SVG report."""

from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
from html import escape
import json
import math
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from filelock import FileLock

from data.parquet.quality import sha256_file
from nanochat.training_routes.admission import parse_training_row


_SECTIONS = {
    "summary": "训练摘要", "configuration": "配置快照", "quality": "数据质量", "mixture": "数据配比",
    "health": "训练健康", "memory": "显存和内存", "performance": "性能和预算", "evaluation": "能力评测",
    "promotion": "阶段晋级", "errors": "异常记录", "checkpoints": "检查点",
    "comparison": "历史版本比较", "final": "最终训练总结",
}
_DOCUMENTS = re.compile(
    r"(?:plan|preflight|training_budget|budget_ledger|best|promoted|final|selection|training_candidates|"
    r"quality|quality_report|data_quality|recipe|sft_recipe|recovery|failure|training_status|evaluation-[a-f0-9]{64}|"
    r"(?:decision|capabilities|context)-\d+|eval-\d+-\d+|(?:sft_eval|meta)_\d+)\.json"
)
_SECRET = re.compile(r"(?i)(?:^|[-_])(?:password|api[-_]?key|secret|access[-_]?token|auth[-_]?token)$")


def _safe(obj):
    """Keep reports portable without copying per-record evaluation text, RNG or credentials."""
    if isinstance(obj, dict):
        return {k: "[redacted]" if _SECRET.search(k) else _safe(v) for k, v in obj.items()
                if k not in {"messages", "samples_by_id", "prompts", "responses", "predictions", "cases",
                             "raw", "source_files", "rank_states", "rng", "rng_state", "indices"}}
    if isinstance(obj, list):
        values = []
        hidden = False
        for value in obj:
            if hidden:
                values.append("[redacted]")
                hidden = False
            elif isinstance(value, str) and value.startswith("--") and _SECRET.search(value.partition("=")[0]):
                option, sep, _ = value.partition("=")
                values.append(option + ("=[redacted]" if sep else ""))
                hidden = not sep
            else:
                values.append(_safe(value))
        return values
    if isinstance(obj, str):
        obj.encode("utf8")
    return obj


def _select(row, *fields):
    return {k: row[k] for k in fields if k in row}


def _number(value):
    return type(value) in (float, int) and math.isfinite(value)


def _csv(value):
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


def _compact(values):
    """Keep endpoints and extrema of each consecutive group for the HTML preview."""
    if len(values) <= 512:
        return values
    kept = [values[0]]
    for index in range(1, len(values) - 1, 8):
        group = values[index:min(index + 8, len(values) - 1)]
        by_value = lambda point: point[1]
        kept.extend(sorted({min(group, key=by_value), max(group, key=by_value)}))
    return kept + [values[-1]]


def _files(root):
    def fail(exc):
        raise exc

    for directory, folders, names in os.walk(root, onerror=fail):
        folder = Path(directory)
        folders[:] = sorted(name for name in folders if not name.startswith(".")
                            and not (folder / name).is_symlink() and name != "tokenizer")
        if "manifest.json" in names and "report.html" in names and "report.json" in names:
            folders.clear()
            continue
        for name in sorted(names):
            failure = folder.name == "failures" and re.fullmatch(r"[a-f0-9]{32}\.json", name)
            if not failure and name not in ("manifest.json", "events.jsonl") and not _DOCUMENTS.fullmatch(name):
                continue
            path = folder / name
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"Expected regular evidence file: {path}")
            yield path


class _Snapshot:
    def __init__(self, root, writer):
        self.root = root
        self.writer = writer
        self.sections = {key: [] for key in _SECTIONS}
        self.series = defaultdict(list)
        self.counts = Counter()
        self.sources = {}
        self.warnings = []
        self.record_ids = set()

    def add(self, section, source, payload):
        if payload:
            self.sections[section].append(dict(source=source, data=_safe(payload)))

    def point(self, source, step, name, value):
        if not _number(value) or type(step) is not int or step < 0:
            return
        self.writer.writerow((_csv(source), step, _csv(name), value))
        key = source, name
        points = self.series[key]
        points.append((step, value))
        self.counts[key] += 1
        if len(points) >= 2048:
            self.series[key] = _compact(points)

    def read(self, path):
        raw = path.read_bytes()
        source = path.relative_to(self.root).as_posix()
        self.sources[source] = dict(sha256=hashlib.sha256(raw).hexdigest(), size=len(raw))
        data = parse_training_row(raw)
        if data.get("fixture") or data.get("is_fixture"):
            self.warnings.append(f"排除测试夹具 {source}")
            return None
        return data

    def recorded(self, source, event):
        name, step = event["event"], event["step"]
        metrics = {}
        if name == "update":
            metrics.update(_select(event, "loss_per_target", "window_ce", "objective", "weighted_loss",
                                   "assistant_ce", "valid_targets", "nominal_tokens", "step_seconds",
                                   "lr_multiplier", "fp16_overflows", "allocated", "reserved", "cuda_ms",
                                   "fetch_ns", "skipped_empty_windows", "gpu_utilization", "gpu_utilization_pct"))
            for i, rate in enumerate(event.get("learning_rates", [])):
                metrics[f"learning_rate.{i}"] = rate
            metrics["global_grad_norm"] = (event.get("gradient_stats") or {}).get("global_grad_norm")
            for group in (event.get("parameter_update_probe") or {}).get("groups", []):
                metrics[f"probe.{group['group_index']}.update_ratio"] = group.get("update_ratio")
            seconds = event.get("step_seconds")
            if _number(seconds) and seconds > 0:
                for unit in ("nominal_tokens", "valid_targets"):
                    if _number(event.get(unit)):
                        metrics[unit + "_per_second"] = event[unit] / seconds
        elif name in ("health", "health_validation", "context_validation", "steady_training", "validation"):
            metrics.update(event.get("metrics", {}))
            metrics.update(_select(event, "bpb", "target_ce", "validation_bpb", "validation_loss"))
            for k, v in event.get("sample", {}).items():
                if (k.startswith("group.") and k.endswith(".update_ratio")
                        or k.startswith(("layer.", "embedding.", "logits.")) and k.endswith(".rms")):
                    metrics[k] = v
            for kind in ("score_changes", "regressions", "protected_retention"):
                metrics.update({f"{kind}.{k}": v for k, v in event.get(kind, {}).items()})
            if name == "health_validation" or event.get("advice") or event.get("stop_requested"):
                self.add("health", source, _select(event, "step", "metrics", "sample_scope", "advice",
                                                  "lr_recommendation", "stop_requested", "regressions",
                                                  "best_step", "promotion_candidate", "curriculum_advice"))
        elif name == "memory_components" or name == "parallel_memory":
            self.add("memory", source, _select(event, "step", "components_bytes", "ranks"))
        elif name == "timing":
            self.add("performance", source, _select(event, "step", "phases_s"))
        if name in ("error", "failed", "exception", "oom", "skipped") or event.get("alerts"):
            self.add("errors", source, _select(event, "event", "step", "alerts", "reason", "error", "message"))
        for key, value in sorted(metrics.items()):
            self.point(source, step, name + "." + key, value)

    def events(self, path):
        source = path.relative_to(self.root).as_posix()
        manifest = path.with_name("manifest.json")
        if not manifest.is_file() or manifest.is_symlink():
            raise ValueError(f"Missing attempt manifest for {source}")
        info = self.read(manifest)
        if info is None:
            return
        fields = ("run_id", "attempt_id", "phase")
        identity = tuple(info[k] for k in fields)
        if not all(isinstance(k, str) and k for k in identity) or identity in self.record_ids:
            raise ValueError(f"Missing or repeated run identity for {source}")
        self.record_ids.add(identity)
        if "run_records" in path.parts and path.parts[-3:-1] != identity[:2]:
            raise ValueError(f"Attempt directory disagrees with {source}")
        self.add("configuration", source, info)
        last, digest, size, count = {}, hashlib.sha256(), 0, 0
        updates, prior_step = 0, -1
        totals, measured, latest = Counter(), Counter(), {}
        with path.open("rb") as stream:
            limit = os.fstat(stream.fileno()).st_size
            while size < limit:
                raw = stream.readline(limit - size)
                if not raw or not raw.endswith(b"\n"):
                    self.warnings.append(f"忽略未写完的最后一条事件 {source}")
                    break
                row = parse_training_row(raw)
                if (tuple(row.get(k) for k in fields) != identity or type(row.get("sequence")) is not int
                        or row["sequence"] != count or not count and row.get("event") != "started"
                        or last.get("event") == "finished" or row.get("fixture") or row.get("is_fixture")):
                    raise ValueError(f"Inconsistent event identity or sequence at {source}:{count+1}")
                if row["event"] == "update":
                    if type(row.get("step")) is not int or row["step"] <= prior_step:
                        raise ValueError(f"Non-increasing update step at {source}:{count+1}")
                    prior_step = row["step"]
                    updates += 1
                    for key in ("valid_targets", "nominal_tokens", "step_seconds"):
                        if _number(row.get(key)) and row[key] >= 0:
                            totals[key] += row[key]
                            measured[key] += 1
                    latest = _select(row, "step", "loss_per_target", "window_ce", "objective",
                                     "committed_targets", "committed_examples", "lr_multiplier")
                self.recorded(source, row)
                last = row
                digest.update(raw)
                size += len(raw)
                count += 1
        self.sources[source] = dict(sha256=digest.hexdigest(), size=size, snapshot_bytes=limit, events=count)
        finished = last.get("event") == "finished"
        if not finished:
            self.warnings.append(f"缺少结束事件 {source}")
        full = {k: value for k, value in totals.items() if measured[k] == updates}
        self.add("summary", source, dict(_select(info, *fields, "started_at_utc"), updates=updates,
                                         last_event=last.get("event"), status=last.get("status") if finished else None,
                                         observed=full, last_update=latest))
        if full.get("step_seconds"):
            perf = {k + "_per_second": full[k] / full["step_seconds"]
                    for k in ("valid_targets", "nominal_tokens") if k in full}
            self.add("performance", source, dict(update_seconds=full["step_seconds"], **perf))
        if finished:
            self.add("final", source, last)
            if last.get("status") != "complete":
                self.warnings.append(f"训练结束状态 {last.get('status')} · {source}")

    def checkpoint(self, source, row):
        step = row["step"]
        if type(step) is not int or step < 0 or int(Path(source).stem.split("_")[-1]) != step:
            raise ValueError(f"Invalid checkpoint step in {source}")
        files = row.get("checkpoint_manifest", {}).get("files", [])
        sizes = [f.get("size") for f in files]
        size = sum(sizes) if sizes and all(type(n) is int and n >= 0 for n in sizes) else None
        self.add("checkpoints", source, dict(
            _select(row, "step", "checkpoint_id", "checkpoint_kind", "run_identity", "parent_checkpoint_id",
                    "source_checkpoint_id", "optimizer_step", "optimizer_ranks", "tokenizer",
                    "model_config_sha256", "sft_final_eval_pending", "stage_id", "checkpoint_saved_wall_time"),
            declared_bytes=size, integrity="NOT VERIFIED"))
        self.add("configuration", source, _select(row, "user_config", "model_config", "training_schedule",
                                                  "training_ops_sha256", "precision_policy"))
        self.add("health", source, _select(row.get("monitor_state", {}),
                                          "last_train_loss", "best_bpb", "best_step", "last_stop", "lr_factor"))
        self.add("evaluation", source, _select(row, "val_bpb", "val_sft_metrics"))
        self.add("performance", source, _select(row, "sft_budget", "optimization_run"))
        exposure = row.get("sft_exposures", {})
        mixture = _select(row, "sft_coverage", "sft_task_supervised_tokens", "sft_source_supervised_tokens",
                          "sft_source_target_share", "sft_tokens", "sampling_state")
        mixture.update(_select(exposure, "local_distribution", "realized_shares"))
        self.add("mixture", source, mixture)
        self.add("quality", source, _select(row, "sft_rejected_reasons"))
        # Checkpoint counters are cumulative snapshots. Never add them across saves or attempts.
        group = str(Path(source).parent) + "/meta"
        for key in ("sft_source_supervised_tokens", "sft_source_target_share", "sft_task_supervised_tokens"):
            for name, value in row.get(key, {}).items():
                self.point(group, step, f"{key}.{name}", value)
        for key, values in exposure.get("local_distribution", {}).get("source_id", {}).items():
            self.point(group, step, f"repeat_ratio.{key}", values.get("repeat_ratio"))
        self.point(group, step, "last_recorded_validation_bpb", row.get("val_bpb"))

    def document(self, path):
        source, name = path.relative_to(self.root).as_posix(), path.name
        if name == "manifest.json" and path.with_name("events.jsonl").exists():
            return
        row = self.read(path)
        if row is None:
            return
        if name.startswith("meta_"):
            self.checkpoint(source, row)
        elif name == "training_budget.json":
            from .resource_budget import _read_state
            state = _read_state(row)
            self.add("performance", source, row)
            used = dict(state["used"], hours=state["seconds"]/3600, gpu_hours=state["gpu_seconds"]/3600)
            for key, value in used.items():
                cap = state["config"].get("max_" + key)
                if cap:
                    self.point(source, used["steps"], f"budget_fraction.{key}", value / cap)
        elif name == "budget_ledger.json":
            self.add("performance", source, row)
        elif name == "training_status.json":
            self.add("summary", source, _select(row, "run_id", "attempt_id", "status", "start_time",
                                               "end_time", "duration", "failures", "last_promoted"))
            if row.get("status") != "complete":
                self.warnings.append(f"训练未完成 {source}")
                self.add("errors", source, _select(row, "error_summary", "recovery_error", "resume_command"))
        elif name in ("recovery.json", "failure.json") or path.parent.name == "failures":
            self.add("errors", source, row)
        elif name == "plan.json":
            self.add("configuration", source, row)
            for stage in row.get("stages", []):
                if "local_recipe" in stage:
                    self.add("mixture", source, dict(planned=stage["local_recipe"]))
        elif name in ("preflight.json", "recipe.json", "sft_recipe.json"):
            self.add("configuration", source, _select(row, "spec", "status", "blockers", "warnings"))
            sft = row.get("sft") or row
            self.add("mixture", source, _select(sft, "source_audit", "distribution", "recipe_sha256"))
            self.add("quality", source, (sft.get("source_audit") or {}).get("quality"))
            self.add("quality", source, sft.get("quality"))
            self.add("quality", source, _select(row, "sources"))
            self.add("memory", source, _select(row, "memory", "resources", "resource_limit"))
            self.add("performance", source, _select(row, "budget", "cycle_estimate"))
            if row.get("blockers"):
                self.warnings.append(f"存在预检阻塞项 {source}")
                self.add("errors", source, _select(row, "blockers"))
        elif name.startswith(("quality", "data_quality")) or row.get("version") in (
            "training-quality-v1", "training-quality-v2", "training-quality-v3",
        ):
            self.add("quality", source, row)
        elif name.startswith(("decision-", "best.", "promoted.", "selection.", "training_candidates.")):
            self.add("promotion", source, row)
            if row.get("passed") is False:
                self.add("errors", source, _select(row, "reason", "passed", "candidate"))
            if name.startswith("decision-"):
                stage = int(path.stem.split("-")[1])
                for key, domains in row.get("candidate", {}).get("domain_regressions", {}).items():
                    self.point(str(path.parent.relative_to(self.root)), stage,
                               "stage.domain_regression_count." + key, len(domains))
        elif name.startswith("evaluation-"):
            from .evaluation import read_evaluation
            self.add("evaluation", source, read_evaluation(path, row))
        elif name.startswith(("sft_eval_", "eval-", "capabilities-", "context-")):
            self.add("evaluation", source, _select(row, "step", "checkpoint_id", "scoring", "validation",
                                                 "chatcore", "test", "scores", "levels", "passed",
                                                 "failures", "metrics", "protocol", "summary", "results"))
            if name.startswith("capabilities-"):
                stage = int(path.stem.split("-")[1])
                for key, item in row.get("results", {}).items():
                    if item.get("protocol"):
                        group = str(path.parent.relative_to(self.root)) + "/" + item["protocol"]
                        for metric in ("score", "regression"):
                            self.point(group, stage, f"stage.{metric}.{key}", item.get(metric))
        elif name == "final.json":
            self.add("final", source, row)
        elif name == "manifest.json":
            if "attempt_id" in row:
                self.warnings.append(f"缺少事件文件 {source}")
            else:
                self.sources.pop(source)

    def result(self):
        if not any(self.sections[key] for key in self.sections if key != "comparison"):
            raise ValueError("No supported training evidence under run root")
        absent = [k for k in self.sections if not self.sections[k]]
        if not self.sections["summary"]:
            self.warnings.append("未找到 RunRecorder 训练事件")
        return dict(version="training-report-v1", generated_at=datetime.now(timezone.utc).isoformat(),
                    status="PARTIAL" if self.warnings else "IMPLEMENTED", warnings=self.warnings,
                    missing_sections=absent, sources=self.sources, sections=self.sections,
                    series=[dict(source=src, metric=key, count=self.counts[src, key], points=_compact(sorted(values)))
                            for (src, key), values in sorted(self.series.items())])


def _chart(series):
    points = series["points"]
    first, last = points[0][0], points[-1][0]
    low, high = min(v for _, v in points), max(v for _, v in points)
    scale = max(abs(high), abs(low)) or 1
    lower, upper = low / scale, high / scale
    coords = []
    for step, value in points:
        x = 16 + 392 * (step - first) / (last - first) if last != first else 212
        y = 110 - 92 * ((value / scale - lower) / (upper - lower)) if upper != lower else 64
        coords.append(f"{x:.1f},{y:.1f}")
    x, y = coords[-1].split(",")
    name = escape(series["metric"])
    axis = "阶段" if series["metric"].startswith("stage.") else "步骤"
    return (
        f'<article><h3>{name}</h3><strong>{points[-1][1]:.5g}</strong>'
        f'<small>区间 {low:.4g} 至 {high:.4g} · {series["count"]} 次记录</small>'
        f'<svg viewBox="0 0 424 126" role="img" aria-label="{name}">'
        '<path stroke="#d8e7e4" d="M16 18H408 M16 64H408 M16 110H408"/>'
        f'<polyline stroke="#14796b" stroke-width="2" fill="none" points="{" ".join(coords)}"/>'
        f'<circle cx="{x}" cy="{y}" r="3.5" fill="#cc641c"/></svg>'
        f'<small>{axis} {first} 至 {last}</small></article>')


def _heatmap(entries):
    layers = defaultdict(dict)
    for item in entries:
        match = re.fullmatch(r"health\.layer\.(\d+)\.(.+)\.rms", item["metric"])
        if match:
            layer, kind = match.groups()
            layers[kind][int(layer)] = item["points"][-1]
    if not layers:
        return ""
    parts = ["<h3>逐层 RMS · 末次采样</h3><p>同一列颜色越深，数值越大。悬停可见采样步骤。</p>",
             "<div class=scroll><table><tr><th>层</th>"]
    parts.extend(f"<th>{escape(k)}</th>" for k in layers)
    parts.append("</tr>")
    maxima = {k: max(v for _, v in rows.values()) or 1 for k, rows in layers.items()}
    for layer in sorted(set().union(*layers.values())):
        parts.append(f"<tr><th>{layer}</th>")
        for k, observations in layers.items():
            if layer in observations:
                step, v = observations[layer]
                alpha = .08 + .45 * v / maxima[k]
                parts.append(f'<td title="步骤 {step}" style="background:rgba(15,144,126,{alpha:.3f})">{v:.4g}</td>')
            else:
                parts.append("<td>—</td>")
        parts.append("</tr>")
    parts.append("</table></div>")
    return "".join(parts)


_STYLE = """
body{font:15px/1.65 system-ui,sans-serif;color:#153734;background:#f4f7f6;margin:0 auto;padding:3vw;max-width:1200px}
h1{font-size:clamp(28px,4vw,46px);margin:12px 0} h2{margin-top:2em} h3{font:600 14px monospace;overflow-wrap:anywhere}
small,p{color:#536e6c}small{display:block} strong{font-size:24px;font-variant-numeric:tabular-nums}
article,details,.scroll{background:#fff;border:1px solid #d8e7e4;border-radius:12px;margin:8px 0;padding:16px}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,305px),1fr));gap:14px}
summary{cursor:pointer;font-weight:600;overflow-wrap:anywhere} svg{width:100%} pre{overflow:auto;max-height:50vh}
.scroll{overflow:auto} table{border-collapse:collapse;font-size:14px;min-width:100%}
th,td{padding:8px 12px;text-align:left;border-bottom:1px solid #d8e7e4;white-space:nowrap}
li{color:#874317}a{color:#0e675b;margin-right:16px}nav{padding:8px 0}
"""


def _render(report, html, md):
    sections = report["sections"]
    label = f'{report["status"]} · {report["generated_at"]}'
    description = ("每次启动独立列示。图中保留端点和局部极值，完整观测值见 CSV。"
                   "未记录的指标留空。报告未加载模型或复验检查点，完成状态仅来自原始事件。")
    html.write('<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
               '<meta name="viewport" content="width=device-width,initial-scale=1">'
               '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; style-src \'unsafe-inline\'">'
               f'<title>训练记录</title><style>{_STYLE}</style><body><small>{label}</small>'
               f'<h1>训练记录</h1><p>{description}</p><nav>')
    html.write("".join(f'<a href="#{k}">{title}</a>' for k, title in _SECTIONS.items()))
    html.write("</nav><ul>")
    md.write(f"# 训练记录\n\n{label}\n\n{description}\n\n")
    for warning in report["warnings"]:
        html.write(f"<li>{escape(warning)}</li>")
        md.write(f"- {escape(warning)}\n")
    html.write("</ul>")
    if sections["summary"]:
        html.write("<div class=scroll><table><tr><th>阶段</th><th>启动 ID</th><th>结束状态</th>"
                   "<th>观测更新次数</th><th>监督 Token</th><th>输入 Token</th><th>更新耗时（秒）</th></tr>")
        for item in sections["summary"]:
            data = item["data"]
            values = [data["phase"], data["attempt_id"][:12], data["status"], data["updates"]]
            values.extend(data["observed"].get(k) for k in ("valid_targets", "nominal_tokens", "step_seconds"))
            html.write("<tr>" + "".join(f"<td>{escape(str(v)) if v is not None else '—'}</td>"
                                         for v in values) + "</tr>")
        html.write("</table></div>")
    by_source = defaultdict(list)
    for series in report["series"]:
        by_source[series["source"]].append(series)
    if by_source:
        html.write("<h2>观测曲线</h2>")
    for i, (source, items) in enumerate(by_source.items()):
        html.write(f'<details {"open" if i == 0 else ""}><summary>{escape(source)}</summary>')
        html.write(_heatmap(items))
        html.write('<div class="cards">')
        for item in items:
            html.write(_chart(item))
        html.write("</div></details>")
    for key, title in _SECTIONS.items():
        entries = sections[key]
        html.write(f'<details id="{key}"><summary>{title} · {len(entries)}</summary>')
        md.write(f"\n## {title}\n\n")
        if not entries:
            html.write("<small>无记录</small>")
            md.write("无记录\n")
        for item in entries:
            content = json.dumps(item, ensure_ascii=False, allow_nan=False, indent=2)
            html.write(f"<pre>{escape(content)}</pre>")
            md.write("    " + content.replace("\n", "\n    ") + "\n\n")
        html.write("</details>")
    html.write("</body></html>")


def _write(path, data):
    with path.open("x", encoding="utf8") as stream:
        json.dump(data, stream, ensure_ascii=False, allow_nan=False, indent=2)


def build_report(root, output, *, comparison=None):
    """Publish reports in a new directory. Never consult a remote store or load tensors."""
    root, output = Path(root).resolve(strict=True), Path(output).absolute()
    if not root.is_dir():
        raise ValueError("Expected a training run directory")
    if comparison is not None and not isinstance(comparison, dict):
        raise ValueError("Expected comparison results as an object")
    output.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output) + ".lock"), TemporaryDirectory(dir=output.parent) as temp:
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        stage = Path(temp) / "report"
        stage.mkdir()
        with (stage / "report.csv").open("x", encoding="utf8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("source", "step_or_stage", "metric", "value"))
            snapshot = _Snapshot(root, writer)
            for path in _files(root):
                if path.name == "events.jsonl":
                    snapshot.events(path)
                else:
                    snapshot.document(path)
            if comparison:
                if comparison.get("fixture") or comparison.get("is_fixture"):
                    raise ValueError("Cannot report fixture comparisons")
                snapshot.add("comparison", "comparison", comparison)
            result = snapshot.result()
        _write(stage / "report.json", result)
        for key, rows in result["sections"].items():
            _write(stage / f"{key}.json", rows)
        with (stage / "report.html").open("x", encoding="utf8") as html, (
                stage / "report.md").open("x", encoding="utf8") as md:
            _render(result, html, md)
        _write(stage / "manifest.json", {"version": result["version"],
                                         "files": {f.name: sha256_file(f) for f in sorted(stage.iterdir())}})
        stage.rename(output)
    return result
