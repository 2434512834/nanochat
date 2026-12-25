"""Check raw benchmark receipts. Never execute a model answer or sandbox payload."""
import hashlib
import math
import re

from nanochat.training_routes.admission import parse_training_row, prompt_key
from . import strict
from .capabilities import number
from .fixed_scoring import sha256_file

VERDICTS = {
    "humaneval": "passed", "mbpp": "passed", "livecodebench": "passed",
    "swe_bench_verified": "resolved", "terminal_bench": "success",
    "bfcl": "correct", "zh_multiturn": "blind_episode_pass",
}
SANDBOX = {"humaneval", "mbpp", "livecodebench", "swe_bench_verified", "terminal_bench"}
LOCAL = {"longbench", "ifeval"}
SCHEMA = "strict-receipts-v1"
RETRIEVAL = {"passage_count": r"(\d+)", "passage_retrieval_en": r"Paragraph (\d+)",
             "passage_retrieval_zh": r"段落(\d+)"}


def interval(score, total, *, fractional=False):
    """Descriptive 95% intervals for independent examples, never a promotion gate."""
    if fractional:
        margin = math.sqrt(math.log(40) / (2 * total))
        mean, method = score, "hoeffding"
    else:
        z = 1.959963984540054
        scale = 1 + z * z / total
        mean = (score + z * z / (2 * total)) / scale
        margin = z * math.sqrt((score * (1 - score) + z * z / (4 * total)) / total) / scale
        method = "wilson"
    return dict(method=method, level=.95, low=max(0., mean - margin), high=min(1., mean + margin))


def _longbench(row, response):
    # This subset shares the same per-reference numeric mention metric. Never
    # fall back to exact match for QA, classification, summarization or code.
    pattern = RETRIEVAL.get(row.get("task"))
    references = row.get("answers")
    if not pattern or not isinstance(references, list) or not references:
        raise ValueError("Unsupported LongBench task or missing references")
    numbers = re.findall(r"\d+", response) if response is not None else []
    values = []
    for reference in references:
        match = re.fullmatch(pattern, reference) if isinstance(reference, str) else None
        if not match:
            raise ValueError("Malformed LongBench reference")
        if response is not None:
            values.append(numbers.count(match[1]) / len(numbers) if numbers else 0.)
    return max(values) if values else None


def _ifeval(row, response):
    ids, kwargs = row.get("instruction_id_list"), row.get("kwargs")
    if (type(row.get("key")) is not int or not isinstance(ids, list) or not ids
            or not isinstance(kwargs, list) or len(kwargs) != len(ids)
            or not all(isinstance(x, str) and x for x in ids)
            or not all(isinstance(x, dict) for x in kwargs)):
        raise ValueError("Incomplete IFEval instruction specification")
    try:
        from instruction_following_eval import evaluation_lib
    except ImportError as error:
        raise RuntimeError("Install the pinned Google Research IFEval evaluator and dependencies") from error
    if response is None:
        return None
    example = evaluation_lib.InputExample(key=row["key"], prompt=row["prompt"],
                                          instruction_id_list=ids, kwargs=kwargs)
    result = evaluation_lib.test_instruction_following_strict(example, {row["prompt"]: response})
    flags = result.follow_instruction_list
    if (len(flags) != len(ids) or not all(type(flag) is bool for flag in flags)
            or result.follow_all_instructions is not all(flags)):
        raise ValueError("Inconsistent strict IFEval output")
    return int(all(flags))


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _metadata(data, metric):
    if not all(_text(data.get(k)) for k in ("hardware", "grader_revision", "commit")):
        raise ValueError("Missing hardware, commit or grader revision")
    if not re.fullmatch("[a-f0-9]{40}", data["commit"]):
        raise ValueError("Expected a full commit SHA")
    if metric in SANDBOX and not _text(data.get("sandbox_id")):
        raise ValueError("Missing isolated evaluator identity")
    generation = data.get("generation")
    if (not isinstance(generation, dict) or type(generation.get("seed")) is not int
            or type(generation.get("max_new_tokens")) is not int or generation["max_new_tokens"] < 1
            or type(generation.get("top_k")) is not int or generation["top_k"] < 0
            or number(generation.get("top_p")) == 0):
        raise ValueError("Incomplete sampling configuration")
    number(generation.get("temperature"), math.inf)
    if number(data.get("elapsed_seconds"), math.inf) <= 0:
        raise ValueError("Missing evaluation time")
    number(data.get("gpu_seconds"), math.inf)


def collect(path, dataset, binding, metric, protocol, sha, ids, tokenizer, *, validate_only=False):
    """Bind every response and verdict to the verified model and pinned input."""
    strict.hashes([tokenizer, sha])
    receipt_sha = sha256_file(path)
    data = strict.read(path)
    expected = dict(binding, metric=metric, protocol=protocol, dataset_sha256=sha,
                    tokenizer_sha256=tokenizer, schema=SCHEMA)
    if (not isinstance(data, dict) or any(data.get(k) != v for k, v in expected.items())
            or ("selection_id" in data) != ("selection_id" in binding)
            or "scores" in data or not isinstance(data.get("items"), list)):
        raise ValueError(f"Wrong raw receipt binding for {metric}")
    strict.digest(data)  # reject non-finite values, including nested metadata
    _metadata(data, metric)
    if sha256_file(dataset) != sha or len(data["items"]) != len(ids):
        raise ValueError("Changed dataset or incomplete response inventory")
    indexed = {}
    for item in data["items"]:
        if not isinstance(item, dict) or not isinstance(item.get("response"), str):
            raise ValueError("Missing raw response")
        key = item.get("sample_hash")
        strict.hashes([key])
        if key in indexed:
            raise ValueError("Duplicate response")
        indexed[key] = item
    if set(indexed) != set(ids):
        raise ValueError("Missing or extra response")
    scores = {}
    with dataset.open(encoding="utf8") as stream:
        for key, line in zip(ids, stream, strict=True):
            row = parse_training_row(line)
            item = indexed[key]
            if prompt_key(row["prompt"]).hex() != key:
                raise ValueError("Dataset prompt changed")
            response = item["response"]
            if metric in LOCAL:
                if set(item) != {"sample_hash", "response"}:
                    raise ValueError("Local regrading rejects supplied verdicts")
                grade = _longbench if metric == "longbench" else _ifeval
                scores[key] = grade(row, None if validate_only else response)
            else:
                field = VERDICTS[metric]
                if (set(item) != {"sample_hash", "response", "response_sha256", field}
                        or item["response_sha256"] != hashlib.sha256(response.encode()).hexdigest()
                        or type(item[field]) is not bool):
                    raise ValueError(f"Invalid {field} verdict or changed response")
                scores[key] = int(item[field])
    if sha256_file(path) != receipt_sha or sha256_file(dataset) != sha:
        raise ValueError("Evaluation inputs changed during scoring")
    if validate_only:
        return {key: data[key] for key in ("generation", "grader_revision", "protocol")}
    score = math.fsum(scores.values()) / len(ids)
    summary = dict(expected)
    for key in ("grader_revision", "hardware", "commit", "generation", "elapsed_seconds", "gpu_seconds", "sandbox_id"):
        if key in data:
            summary[key] = data[key]
    summary.update(receipt_sha256=receipt_sha, total=len(ids), score=score,
                   scoring="local_regrade" if metric in LOCAL else "external_verdict",
                   interval=interval(score, len(ids), fractional=metric == "longbench"))
    if binding["split"] == "dev":
        summary.update(items=data["items"], scores=scores)
    return summary


def protocol_id(record):
    return strict.digest([record["protocol"], record["grader_revision"], record["generation"]])


def verify_archives(folder, report, tokenizer):
    """Check archived per-example evidence before development selection."""
    protocols = {}
    for name in sorted(LOCAL | set(VERDICTS)):
        row = report["results"][name]
        record = strict.read(folder / (name + ".receipts.json"))
        expected = dict(schema=SCHEMA, checkpoint_id=report["checkpoint_id"], split="dev",
                        tokenizer_sha256=tokenizer, metric=name, protocol=row["protocol"],
                        dataset_sha256=row["dataset_sha256"], receipt_sha256=row["receipt_sha256"])
        if (strict.digest(record) != row["archive_digest"] or any(record.get(k) != v for k, v in expected.items())
                or row["receipt_protocol"] != protocol_id(record)
                or set(record["scores"]) != set(row["sample_hashes"])):
            raise ValueError("Changed raw receipt archive")
        values = [number(record["scores"][k]) for k in row["sample_hashes"]]
        if row["score"] != math.fsum(values) / len(values):
            raise ValueError("Score differs from raw receipt archive")
        protocols[name] = protocol_id(record)
    return protocols
