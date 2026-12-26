"""Export blind prompts, run local checkpoints without a key, score private suites offline."""

import argparse
import json
from hashlib import sha256
from html import escape
from pathlib import Path

from data.parquet.quality import sha256_file
from eval.fixed_scoring import load_suite, summarize_results
from eval.near_overlap import _normalize, scan_near_overlap
from nanochat.corpus.release import new_directory
from nanochat.training_routes.admission import (
    parse_training_row,
    read_jsonl_snapshot,
    required_text,
)


def _bytes(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()


def challenge(suite, digest, train):
    cases, _ = load_suite(suite, expected_sha256=digest)
    raw = suite.read_bytes()
    if (
        sha256(raw).hexdigest() != digest
        or list(read_jsonl_snapshot(raw, suite)) != cases
    ):
        raise ValueError("Ambiguous suite")
    if not train or any("episode_id" in c or len(c["messages"]) != 1 for c in cases):
        raise ValueError("Supply training logs and independent single-turn prompts")
    audit = scan_near_overlap(cases, train, min_contained_chars=4)
    if audit["matches"] or audit["unique_prompts"] != len(cases):
        raise ValueError("Duplicate, empty or leaked blind prompt")
    public, ids = [], {}
    for c in cases:
        question = c["messages"][0]["content"]
        name = sha256(question.encode()).hexdigest()
        ids[name] = c["id"]
        public.append({"id": name, "question": question})
    # Short questions can be contained verbatim in a larger record with no shared 4-gram.
    short = {
        _normalize(p["question"]) for p in public if len(_normalize(p["question"])) < 4
    }
    from eval.training_text import training_texts

    for source in audit["sources"]:
        path = Path(source["path"])
        raw = path.read_bytes()
        if source["sha256"] != sha256(raw).hexdigest():
            raise ValueError("Training source changed")
        for row in read_jsonl_snapshot(raw, path):
            texts = [_normalize(t) for t in training_texts(row)]
            if not any(texts) or any(q in t for q in short for t in texts):
                raise ValueError("Unauditable or leaked training row")
    return cases, ids, _bytes(sorted(public, key=lambda p: p["id"])), audit


def predict(public, model, step, device, budget, out):
    import torch

    from nanochat.checkpoint_manager import build_model
    from nanochat.training_routes.admission import parse_training_json

    raw = public.read_bytes()
    questions = parse_training_json(raw)
    if not isinstance(questions, list) or not questions or budget < 1:
        raise ValueError("Empty challenge or invalid budget")
    net, tok, meta = build_model(model, step, torch.device(device), "eval")
    predictions = {}
    for item in questions:
        if (
            not isinstance(item, dict)
            or set(item) != {"id", "question"}
            or item["id"]
            != sha256(required_text(item["question"], "question").encode()).hexdigest()
            or item["id"] in predictions
        ):
            raise ValueError("Invalid public prompt")
        prompt = tok.render_next_turn(item["question"])
        if len(prompt) + budget > net.config.sequence_len:
            raise ValueError("Generation exceeds checkpoint context")
        generated = []
        for token in net.generate(prompt, max_tokens=budget, temperature=0):
            if token == tok.encode_special("<|assistant_end|>"):
                break
            generated.append(token)
        predictions[item["id"]] = tok.decode(generated)
    result = {
        "model": meta["checkpoint_id"],
        "public_sha256": sha256(raw).hexdigest(),
        "predictions": predictions,
        "budget": budget,
    }
    with out.open("xb") as stream:
        stream.write(_bytes(result))


def compare(suite, digest, train, runs, out):
    cases, ids, public, audit = challenge(suite, digest, train)
    public_id = sha256(public).hexdigest()
    reports, lines, details = {}, [], []
    questions = {case["id"]: case["messages"][0]["content"] for case in cases}
    budget = None
    for path in runs:
        raw = path.read_bytes()
        run = parse_training_row(raw)
        model = required_text(run.get("model"), "model")
        if model in reports or run.get("public_sha256") != public_id:
            raise ValueError("Duplicate model or different blind challenge")
        if (
            type(run.get("budget")) is not int
            or run["budget"] < 1
            or (budget is not None and run["budget"] != budget)
        ):
            raise ValueError("Results require matching positive generation budgets")
        budget = run["budget"]
        values = run["predictions"]
        if not isinstance(values, dict) or set(values) != set(ids):
            raise ValueError("Incomplete or extra predictions")
        report = summarize_results(cases, {ids[k]: v for k, v in values.items()})
        reports[model] = dict(
            prediction_sha256=sha256(raw).hexdigest(),
            budget=run.get("budget"),
            **report,
        )
        domains = "、".join(
            f"{escape(key)} {v['correct']}/{v['total']}"
            for key, v in report["by_domain"].items()
        )
        strict = report["scoring"]["strict"]["overall"]
        label = escape(model)
        overall = report["overall"]
        lines.append(
            f"<tr><th scope='row'><code>{label}</code></th><td>{strict['accuracy']:.2%}</td>"
            f"<td><strong>{overall['accuracy']:.2%}</strong> · {overall['correct']}/{overall['total']}</td>"
            f"<td>{domains}</td></tr>"
        )
        rows = []
        for item in report["items"]:
            verdict = "命中" if item["correct"] else "未命中"
            rows.append(
                f"<tr><td>{escape(questions[item['id']])}</td>"
                f"<td>{escape(item['answer'])}</td><td>{escape(item['completion'])}</td>"
                f"<td>{verdict}</td></tr>"
            )
        details.append(
            f"<details><summary><code>{label}</code></summary><div><table>"
            "<thead><tr><th>题目</th><th>参考</th><th>模型回答</th><th>规则判定</th></tr></thead>"
            f"<tbody>{''.join(rows)}</tbody></table></div></details>"
        )
    if not reports:
        raise ValueError("No runs")
    result = {
        "suite_sha256": digest,
        "public_sha256": public_id,
        "overlap": audit,
        "models": reports,
    }
    page = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1"><title>盲测对比</title>
    <style>
    body{{max-width:1040px;margin:5vh auto;padding:0 5%;font:16px/1.6 system-ui;color:#183445}}
    header{{border-top:5px solid #11706b;padding-top:1rem}}small,strong{{color:#086762}}
    h1,h2{{line-height:1.25}}h2{{font-size:1.2rem;margin-top:2.2rem}}
    div{{overflow-x:auto}}table{{border-collapse:collapse;width:100%;text-align:left;min-width:660px}}
    td,th{{padding:1em;border-bottom:1px solid #d7e3e1;vertical-align:top;white-space:pre-wrap}}
    thead{{background:#eaf3f2}}code,td{{overflow-wrap:anywhere}}code{{font-size:.88rem}}
    summary{{cursor:pointer;padding:1em 0}}details{{border-bottom:1px solid #d7e3e1}}
    footer{{margin:2rem 0;color:#516673;font-size:.9rem}}a{{color:#086762}}
    </style></head><body><header><small>NANOCHAT · 离线评测</small><h1>盲测对比</h1>
    <p>{len(reports)} 个检查点　/　{len(cases)} 道题　/　每题最多 {budget} 个生成 token</p></header>
    <div><table><thead><tr><th>检查点</th><th>严格正确率</th><th>规则正确率</th><th>分领域命中</th></tr></thead>
    <tbody>{"".join(lines)}</tbody></table></div>
    <h2>逐题核对</h2><p>展开检查点查看私有参考答案与实际输出。此报告仅供评分方使用。</p>
    {"".join(details)}
    <footer>重叠检查覆盖提供的 {len(train)} 份训练文件。<a href="report.json">完整 JSON</a>
    <p>题库 SHA256　<code>{digest}</code></p></footer></body></html>"""
    with new_directory(out) as tmp:
        (tmp / "report.json").write_bytes(_bytes(result))
        (tmp / "index.html").write_text(page, encoding="utf8")
        if sha256_file(suite) != digest or any(
            sha256_file(s["path"]) != s["sha256"] for s in audit["sources"]
        ):
            raise ValueError("Evaluation source changed")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    for action in ("export", "score"):
        p = actions.add_parser(action)
        p.add_argument("--suite", type=Path, required=True)
        p.add_argument("--sha256", required=True)
        p.add_argument("--train", type=Path, nargs="+", required=True)
        p.add_argument("--out", type=Path, required=True)
        if action == "score":
            p.add_argument("--runs", type=Path, nargs="+", required=True)
    p = actions.add_parser("predict")
    for arg in ("public", "model", "out"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--step", type=int, required=True)
    p.add_argument("--budget", type=int, default=32)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    a = parser.parse_args()
    if a.action == "export":
        public = challenge(a.suite, a.sha256, a.train)[2]
        with a.out.open("xb") as f:
            f.write(public)
    elif a.action == "predict":
        predict(a.public, a.model, a.step, a.device, a.budget, a.out)
    else:
        compare(a.suite, a.sha256, a.train, a.runs, a.out)


if __name__ == "__main__":
    main()
