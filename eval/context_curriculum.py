"""Length-specific retrieval and compositional probes for curriculum promotion."""

import hashlib
import random
import re

LEVELS = {
    2048: "language",
    4096: "dialogue",
    8192: "narrative",
    12288: "paragraphs",
    16384: "paragraphs",
    32768: "documents",
    65536: "code",
    131072: "planning",
    1048576: "research",
}
POSITIONS = ("head", "middle", "tail")
EXTRA_TASKS = frozenset((*LEVELS.values(), "multi", "update"))


def validate_checks(config):
    extra = config.get("extra_tasks", [])
    if (not isinstance(extra, list) or any(k not in EXTRA_TASKS for k in extra)
            or len(extra) != len(set(extra))):
        raise ValueError("Unknown or duplicate extra context task")
    for key in ("min_retrieval", "min_understanding", "max_drop"):
        value = config[key]
        if type(value) not in (int, float) or not 0 <= value <= 1 or (key != "max_drop" and not value):
            raise ValueError(f"Invalid context threshold {key}")
    for key in ("repeats", "budget"):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f"Invalid {key}")
    for key in ("min_full_fraction", "min_binding"):
        if key in config and (type(config[key]) not in (int, float) or not 0 < config[key] <= 1):
            raise ValueError(f"{key} must be in (0,1]")


def problem(kind, rng, *, swap=False):
    key = f"K{rng.randrange(100000, 999999)}"
    a, b, c = rng.sample(range(101, 999), 3)
    if kind == "multi":
        labels = ("仓库", "货架", "箱子")
        records = [f"{key} 的{name}编号是 {v}。" for name, v in zip(labels, (a, b, c))]
        rng.shuffle(records)
        return records, f"按仓库、货架、箱子的顺序把 {key} 的三个编号连写成九位整数。", int(f"{a}{b}{c}")
    if kind == "update":
        records = [f"{key} 账户初始额度为 {a} 元。", f"{key} 额度改为 {b} 元，取代原始值。",
                   f"{key} 的客户申请了 {c} 元额度，仍未获批。"]
        return records, f"{key} 的现行有效额度是多少元？", b
    if kind == "binding":
        # Both destinations occur in both variants. Only the order in the
        # middle routing table changes, independently of the final table.
        lane = rng.randrange(2)
        order = rng.randrange(2) ^ swap
        stations = ("东站", "西站")
        table = [f"{key} 的{station}领取码为 {code}。" for station, code in zip(stations, (b, c))]
        rng.shuffle(table)
        return ([f"订单 {key} 走{'甲乙'[lane]}线。",
                 f"{key} 的甲线、乙线依次到达以下两站：\n"
                 f"{stations[order]}\n{stations[1-order]}",
                 "".join(table)], f"订单 {key} 的领取码是多少？", (b, c)[lane ^ order])
    if kind in POSITIONS:
        parts = ["", "", ""]
        parts[POSITIONS.index(kind)] = f"记录 {key} 的数值为 {a}。"
        return parts, f"记录 {key} 的数值是多少？", a
    if kind == "research":
        return ([f"项目 {key} 采用实验批次 A{a}，其余批次无效。",
                 f"批次 A{a} 的原始读数为 {b}，按规程 B{a} 校正。",
                 f"规程 B{a} 已修订，读数需减去 {c}，废弃旧版加法。"],
                f"项目 {key} 校正后的读数是多少？", b-c)
    if kind == "dialogue":
        return (
            [
                f"用户：请为 {key} 预留 {a} 件。助手：好的。",
                f"用户：把 {key} 的预留改成 {b} 件。助手：已修改。",
                f"用户：再给 {key} 追加 {c} 件，其他订单不变。",
            ],
            f"{key} 最终预留多少件？",
            b + c,
        )
    if kind == "code":
        return (
            [
                f"def f_{key}(x): return x + {a}",
                f"def g_{key}(x): return f_{key}(x) - {b}",
                f"result_{key} = g_{key}({c})",
            ],
            f"result_{key} 的值是多少？",
            a - b + c,
        )
    if kind in ("narrative", "language"):
        return (
            [
                f"{key} 的包裹交给了快递员甲{a}。",
                f"甲{a} 只把包裹送往站点乙{b}。",
                f"乙{b} 在第 {c} 号街区。",
            ],
            f"{key} 的包裹送往几号街区？",
            c,
        )
    if kind == "paragraphs":
        return (
            [f"项目 {key} 预算 {a} 元。", f"项目 {key} 后来追加预算 {b} 元。", f"项目 {key} 支出 {c} 元。"],
            f"{key} 的预算余额是多少元？",
            a + b - c,
        )
    if kind == "documents":
        return (
            [
                f"合同 {key} 的采购单号为 {a}。",
                f"采购单 {a} 的数量是 {b} 件。",
                f"发票注明采购单 {a} 的单价是 {c} 元。",
            ],
            f"合同 {key} 的采购总价是多少元？",
            b * c,
        )
    return (
        [
            f"任务 {key} 的第一步耗时 {a} 秒。",
            f"{key} 第二步在第一步完成后启动，耗时 {b} 秒。",
            f"{key} 第三步与第一步同时开始，耗时 {c} 秒。",
        ],
        f"{key} 全部完成最少需要多少秒？",
        max(a + b, c),
    )


def probe(tok, length, budget, kind, seed, *, swap=False):
    """Reserve output tokens and pad with full distractor records, never crop evidence."""
    rng = random.Random(seed)
    parts, question, answer = problem(kind, rng, swap=swap)
    header = [tok.get_bos_token_id()] + tok.encode("阅读全部材料，最后只回答一个整数。\n")
    tail = tok.encode("\n问题：" + question + "\n答案：")
    # Encode lines separately so a permutation preserves the exact token budget.
    blocks = [[t for line in p.split("\n") for t in tok.encode(line + "\n")] for p in parts]
    room = length - budget - len(header) - len(tail) - sum(map(len, blocks))
    if room < 32 or budget < len(tok.encode(str(answer))) + 1:
        raise ValueError("Insufficient context or generation budget for this probe")
    space = tok.encode(" ")
    if len(space) != 1:
        raise ValueError("Probe padding requires a single-token space")

    protected = set(re.findall(r"\d+", "".join(parts)))

    def padding(n):
        result = []
        while len(result) < n:
            other, _, _ = problem(kind, rng)
            distractor = rng.choice([p for p in other if p])
            if protected.intersection(re.findall(r"\d+", distractor)):
                continue
            line = tok.encode(distractor + "\n")
            if len(result) + len(line) > n:
                break
            result.extend(line)
        return result + space * (n - len(result))

    ids = list(header)
    spans = []
    for i, block in enumerate(blocks):
        if parts[i]:
            spans.append([len(ids), len(ids) + len(block)])
        ids.extend(block)
        if i < 2:
            ids.extend(padding(room // 2 if i == 0 else room - room // 2))
    ids.extend(tail)
    return ids, str(answer), spans


def measure(engine, tok, length, config):
    rows, scores = [], {}
    budget = config["budget"]
    task = LEVELS.get(length, "paragraphs")
    kinds = [*POSITIONS, task]
    kinds.extend(k for k in config.get("extra_tasks", []) if k != task)
    if "min_binding" in config:
        kinds.append("binding")
    for kind in kinds:
        hits = 0
        variants = 2 if kind == "binding" else 1
        for trial in range(config["repeats"] * variants):
            index, variant = divmod(trial, variants)
            seed = f"{config.get('seed', 42)}:{length}:{kind}:{index}"
            ids, expected, spans = probe(tok, length, budget, kind, seed, swap=bool(variant))
            if len(ids) + budget != length:
                raise ValueError("Probe length mismatch")
            output, _, meta = engine.generate_batch(
                ids,
                num_samples=1,
                temperature=0.0,
                max_tokens=budget,
                prefill_chunk_size=min(2048, len(ids)),
                enable_tools=False,
                return_metadata=True,
            )
            if output[0][: len(ids)] != ids:
                raise ValueError("Context truncated or modified")
            answer = tok.decode(output[0][len(ids) :]).strip()
            reason = meta[0]["finish_reason"]
            ok = reason == "eos" and answer == expected
            if variants == 1:
                hits += ok
            elif variant:
                if rows[-1]["expected"] == expected or rows[-1]["evidence_spans"] != spans:
                    raise ValueError("Invalid paired binding probe")
                hits += rows[-1]["correct"] and ok
            rows.append(
                {
                    "kind": kind,
                    **({"variant": variant} if variants == 2 else {}),
                    "seed": seed,
                    "input_tokens": len(ids),
                    "evidence_spans": spans,
                    "input_hash": hashlib.sha256(str(ids).encode()).hexdigest(),
                    "expected": expected,
                    "answer": answer,
                    "finish_reason": reason,
                    "correct": ok,
                }
            )
        scores[kind] = hits / config["repeats"]
    return {
        "supported": True,
        "task": task,
        "length": length,
        "budget": budget,
        "scores": scores,
        "rows": rows,
    }


def judge(results, baseline, config):
    failures = []
    if not results or not baseline.keys() <= results.keys():
        raise ValueError("Missing context levels")
    for length, report in results.items():
        old = baseline.get(length)
        if not report["supported"]:
            failures.append(f"{length}:unsupported")
        if old and [r["input_hash"] for r in old["rows"]] != [r["input_hash"] for r in report["rows"]]:
            raise ValueError("Short-context probes differ from the baseline")
        thresholds = {k: config["min_retrieval"] for k in POSITIONS}
        thresholds[report["task"]] = config["min_understanding"]
        thresholds.update(dict.fromkeys(config.get("extra_tasks", []), config["min_understanding"]))
        if "min_binding" in config:
            thresholds["binding"] = config["min_binding"]
        for kind, threshold in thresholds.items():
            score = report["scores"][kind]
            if type(score) not in (int, float) or not 0 <= score <= 1:
                raise ValueError("Invalid context score")
            if score < threshold or (old and score + config["max_drop"] < old["scores"][kind]):
                failures.append(f"{length}:{kind}")
    return failures


def evaluate_checkpoint(directory, step, checkpoint_id, config, baseline):
    import torch

    from nanochat.checkpoint_manager import build_model
    from nanochat.engine import Engine

    model, tok, meta = build_model(directory, step, torch.device(config.get("device", "cpu")), "eval")
    if meta["checkpoint_id"] != checkpoint_id:
        raise ValueError("Context candidate changed")
    engine = Engine(model, tok)
    lengths = sorted({int(k) for k in baseline} | {model.config.sequence_len})
    with torch.inference_mode():
        results = {str(n): measure(engine, tok, n, config) for n in lengths}
    failures = judge(results, baseline, config)
    training = meta.get("stage_training", {})
    exposure = training.get("exposure")
    if "min_full_fraction" in config and (training.get("objective") == "cpt" or exposure is not None):
        check_exposure(exposure, config["min_full_fraction"], failures)
    return {"checkpoint_id": checkpoint_id, "levels": results, "failures": failures, "exposure": exposure}


def check_exposure(exposure, minimum, failures):
    if not isinstance(exposure, dict):
        raise ValueError("Missing CPT training exposure")
    full, total = exposure.get("full_length_sequences"), exposure.get("sequences")
    if type(total) is not int or type(full) is not int or total <= 0 or not 0 <= full <= total:
        raise ValueError("Invalid CPT training exposure")
    if full / total < minimum:
        failures.append("insufficient_full_length_training")
