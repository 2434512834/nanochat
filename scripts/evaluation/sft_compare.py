"""Compare the best SFT checkpoint with its starting Base on a separate test set."""

import argparse
import re
from collections import Counter, defaultdict
from contextlib import nullcontext
from itertools import zip_longest
from pathlib import Path
from unicodedata import normalize

import torch

from chat.engine import Engine
from nanochat.data_quality.article_lineage import article_isolation, article_keys, record_metadata
from scripts.evaluation.generation_metrics import GenerationMetrics
from nanochat.data_loaders.disk_rows import DiskRows
from data.dialogue_quality import open_dialogue_diagnostics
from nanochat.data_quality.text_cleaning import DEFAULT_SFT_TEXT_PROFILE, TEXT_PROFILES, semantic_text_key
from nanochat.fingerprints import stable_file_snapshot, strict_json_loads
from nanochat.report_artifacts import (
    atomic_write_json_with_rows,
    ensure_distinct_paths,
    validate_output_target,
)
from nanochat.runtime.checkpoint_identity import (
    CHECKPOINT_SHA256_KEY,
    RESOLVED_BEST_VERSION_KEY,
    RESOLVED_CHECKPOINT_KEY,
    TOKENIZER_FINGERPRINT_KEY,
    normalize_parent_checkpoint,
)
from nanochat.post_training.sft_contexts import supervised_contexts
from nanochat.runtime.checkpoint_manager import load_model, parse_checkpoint_step
from nanochat.runtime.training_contract import validate_training_contract_integrity
from scripts.evaluation.dialogue_eval import (
    ASSISTANT_PREFILL_MODE,
    GENERATION_PROFILES,
    count_turn_outcomes,
    generate_dialogue,
)
from tasks.common import collect_hub_dataset_contracts
from tasks.sft.sft_audit import (
    AUDIT_SCHEMA,
    audit_split,
    build_data_contract,
    digest,
    leakage_between,
    message_text,
    stable_json,
)
from tasks.sft_mixture_config import build_task, normalize_mixture_config
from tasks.verifiers import DEFAULT_VERIFIER_REGISTRY, MathAnswerVerifier, VerificationResult
from nanochat.post_training.reasoning import extract_final_answer

GROUPS = ("paraphrase", "novel", "multi_turn")
SCORING = ("exact", "math", "review")
HISTORIES = ("reference", "generated")


def audit_sources(name, sources, diagnostics=None):
    return audit_split(
        name,
        [source["path"] for source in sources],
        formats=[source["format"] for source in sources],
        text_profiles=[source["text_profile"] for source in sources],
        keep_messages=False,
        dialogue_diagnostics=diagnostics,
    )


def audit_article_holdout(split, rows, test):
    def articles(records):
        for row in records:
            yield row["source"], article_keys(row.get("metadata", {}), source=row["source"])

    report = article_isolation(articles(rows), articles(test["_rows"]))
    if not report["formal_training_allowed"]:
        raise ValueError(
            f"final test article isolation failed against SFT {split}: "
            f"missing={report['missing_lineage']}, conflicts={report['conflicts'][:3]}"
        )
    return report


def verify_hub_holdout(metadata, components, test, config_path):
    config_path = config_path or (metadata.get("sft_mixture_plan") or {}).get("config_path")
    if not config_path:
        raise ValueError("the checkpoint-bound SFT mixture config is required to audit Hub data")
    payload, identity = stable_file_snapshot(config_path)
    config_contract = {
        "schema": "nanochat.sft_mixture_config.v1",
        "bytes": identity["bytes"],
        "sha256": identity["sha256"].removeprefix("sha256:"),
    }
    if config_contract != components.get("mixture", {}).get("config"):
        raise ValueError("the SFT mixture config differs from the checkpoint")
    config = normalize_mixture_config(
        strict_json_loads(payload, source=config_path),
        source=str(config_path),
    )
    tasks = {
        split: [build_task(entry) for entry in config[split] if entry["task"] != "local_sft"]
        for split in ("train", "val")
    }
    if (
        collect_hub_dataset_contracts(*tasks["train"], *tasks["val"])
        != components["builtin_hub_datasets"]
    ):
        raise ValueError("the cached Hub datasets differ from the checkpoint")
    prompts = {row["prompt_hash"] for row in test["_rows"]}
    contexts = {key for row in test["_rows"] for key in row["supervised_context_hashes"]}
    def hub_rows(split, sources):
        for task in sources:
            for index in range(len(task)):
                row = task[index]
                messages = row["messages"]
                task_name = type(task).__name__
                if digest(semantic_text_key(message_text(messages, role="user"))) in prompts or any(
                    key in contexts for key, _ in supervised_contexts(messages)
                ):
                    raise ValueError(f"final test overlaps SFT {split} Hub source {task_name}")
                source = f"{split}:{task_name}:{index}"
                yield {"source": source, "metadata": record_metadata(row, source=source)}

    return {
        f"hub_{split}": audit_article_holdout(f"{split} Hub sources", hub_rows(split, sources), test)
        for split, sources in tasks.items() if sources
    }


def verify_holdout(metadata, audit, train, validation, test, config_path):
    components = metadata.get("sft_data_contract", {}).get("components", {})
    bound = components.get("normalized_data_audit")
    if "data_plugin" in components or not (bound or "builtin_hub_datasets" in components):
        raise ValueError("the checkpoint must bind auditable local or built-in Hub SFT data")
    isolation = {}
    if bound:
        if audit is None:
            raise ValueError("--sft-audit is required for checkpoint-bound local data")
        contract = build_data_contract(train, validation)
        if contract != bound.get("data_contract") or contract != audit.get("data_contract"):
            raise ValueError(
                "the current train/validation data differs from the checkpoint-bound audit"
            )
        local_splits = [(name, split) for name, split in (("train", train), ("validation", validation)) if split is not None]
        for name, split in local_splits:
            leaks = leakage_between(split, test)
            counts = {key: len(values) for key, values in leaks.items() if values}
            if counts:
                raise ValueError(f"final test overlaps SFT {name}: {counts}")
        for name, split in local_splits:
            isolation[f"local_{name}"] = audit_article_holdout(name, split["_rows"], test)
    elif audit is not None:
        raise ValueError("the checkpoint does not bind the supplied local SFT audit")
    if "builtin_hub_datasets" in components:
        isolation.update(verify_hub_holdout(metadata, components, test, config_path))
    return isolation


def require_checkpoint(metadata):
    reference = metadata[RESOLVED_CHECKPOINT_KEY]
    if CHECKPOINT_SHA256_KEY not in reference:
        raise ValueError("comparison requires a checkpoint with a verified SHA-256")
    return reference


def load_parent(child, device, tokenizer_fingerprint):
    data_contract = child["sft_data_contract"]
    seen = set()
    while True:
        reference = normalize_parent_checkpoint(child.get("parent_checkpoint"))
        if reference is None or reference["source"] not in {"base", "sft"}:
            raise ValueError(
                "the SFT checkpoint must descend directly from Base through SFT resumes"
            )
        if (
            reference["source"] == "sft"
            and child.get("conversion_method") != "resume_supervised_fine_tuning"
        ):
            raise ValueError("an SFT parent must be linked by an exact resume")
        identity = reference.get(CHECKPOINT_SHA256_KEY)
        if not identity or identity in seen:
            raise ValueError("SFT checkpoint ancestry is incomplete or cyclic")
        seen.add(identity)
        model, tokenizer, metadata = load_model(
            reference["source"],
            device,
            phase="eval",
            model_tag=reference["model_tag"],
            step=reference["step"],
        )
        if require_checkpoint(metadata) != reference:
            raise ValueError("loaded parent does not match the checkpoint-bound identity")
        if metadata.get(TOKENIZER_FINGERPRINT_KEY) != tokenizer_fingerprint:
            raise ValueError("checkpoint ancestry uses different tokenizers")
        if reference["source"] == "base":
            return model, tokenizer, reference
        if metadata.get("sft_data_contract") != data_contract:
            raise ValueError(
                "SFT training or validation data changed across the checkpoint ancestry"
            )
        child = metadata
        del model, tokenizer


CHECK_DIMENSIONS = {
    "entity": "entity_consistency",
    "number": "number_consistency",
    "instruction": "verifiable_instruction",
}


NUMBER_TOKEN = re.compile(r"[+-]?[0-9]+(?:[.,][0-9]+)*")


class NumericTokenCheck:
    """Check decimal token occurrences without matching digits inside other numbers."""

    def __init__(self, expected):
        if not isinstance(expected, list) or not expected or any(
            not isinstance(token, str) or not NUMBER_TOKEN.fullmatch(token) for token in expected
        ):
            raise ValueError("numeric_tokens verifier requires a non-empty array of decimal strings")
        self.expected = Counter(expected)

    def verify(self, problem, answer):
        actual = Counter(NUMBER_TOKEN.findall(normalize("NFKC", answer)))
        correct = actual == self.expected
        return VerificationResult(correct, "numeric_tokens", score=float(correct))


def case_verifiers(case):
    specs = case.get("metadata", {}).get("evaluation_checks", {})
    if not isinstance(specs, dict):
        raise ValueError("evaluation_checks must map assistant message indices to verifier definitions")
    checks = {}
    for raw_index, dimensions in specs.items():
        if not isinstance(raw_index, str) or not raw_index.isascii() or not raw_index.isdigit():
            raise ValueError("evaluation check indices must be decimal strings")
        index = int(raw_index)
        if str(index) != raw_index or index >= len(case["messages"]) or case["messages"][index]["role"] != "assistant":
            raise ValueError(f"evaluation check index {raw_index} must refer to an assistant message")
        if not isinstance(dimensions, dict) or not dimensions or set(dimensions) - CHECK_DIMENSIONS.keys():
            raise ValueError(f"invalid evaluation check dimensions at message {index}")
        bindings = {}
        for name, spec in dimensions.items():
            if name == "number" and isinstance(spec, dict) and spec.get("type") == "numeric_tokens":
                verifier = NumericTokenCheck(spec.get("expected"))
            else:
                verifier = DEFAULT_VERIFIER_REGISTRY.build(spec, online_safe_only=True)
            if verifier is None:
                raise ValueError(f"missing verifier for {name} at message {index}")
            bindings[CHECK_DIMENSIONS[name]] = verifier
        checks[index] = bindings
    return checks


def evaluate_cases(model, tokenizer, cases, *, context_limit, max_new_tokens, generation_profile="greedy"):
    engine = Engine(model, tokenizer)
    turns = DiskRows()
    for index, case in enumerate(cases):
        checks = case_verifiers(case)
        histories = HISTORIES if case["group"] == "multi_turn" else ("reference",)
        for history in histories:
            for turn in generate_dialogue(
                engine,
                tokenizer,
                case["messages"],
                context_limit=context_limit,
                max_new_tokens=max_new_tokens,
                history=history,
                require_full_budget=True,
                generation_profile=generation_profile,
            ):
                if case["scoring"] != "exact":
                    turn.pop("exact_match", None)
                if case["scoring"] == "math" and turn["status"] == "generated":
                    expected = extract_final_answer(turn["reference"])
                    answer = extract_final_answer(turn["generation"])
                    turn["verifier_correct"] = MathAnswerVerifier(expected).verify("", answer).correct
                if turn["status"] == "generated" and turn["message_index"] in checks:
                    prompt = turn["context"][-1]["content"]
                    turn["verifiable_checks"] = {
                        name: verifier.verify(prompt, turn["generation"]).correct
                        for name, verifier in checks[turn["message_index"]].items()
                    }
                turns.append([[index, history, turn["message_index"]], turn])
    turns.flush()
    return turns


def paired_report(cases, base_turns, sft_turns):
    summaries = defaultdict(lambda: defaultdict(int))
    outcomes = defaultdict(lambda: {"base": Counter(), "sft": Counter()})
    paired_scores = defaultdict(Counter)
    generation_metrics = defaultdict(lambda: {"base": GenerationMetrics(), "sft": GenerationMetrics()})
    rows = DiskRows()
    for left, right in zip_longest(base_turns, sft_turns):
        if left is None or right is None or left[0] != right[0]:
            raise RuntimeError("Base and SFT produced different evaluation turn identities")
        key, base = left
        index, history, message_index = key
        case = cases[index]
        sft = right[1]
        is_followup = any(m["role"] == "assistant" for m in case["messages"][:message_index])
        bucket = "followup" if is_followup else "first"
        stratum = (case["group"], history, case["scoring"], bucket)
        counts = summaries[stratum]
        count_turn_outcomes(outcomes[stratum]["base"], base)
        count_turn_outcomes(outcomes[stratum]["sft"], sft)
        generation_metrics[stratum]["base"].add(base)
        generation_metrics[stratum]["sft"].add(sft)
        counts["turns"] += 1
        base_generated = base["status"] == "generated"
        sft_generated = sft["status"] == "generated"
        counts["base_generated"] += base_generated
        counts["sft_generated"] += sft_generated
        counts["paired_generated"] += base_generated and sft_generated
        if case["scoring"] != "review":
            metric = "exact_match" if case["scoring"] == "exact" else "verifier_correct"
            counts["base_matches"] += base.get(metric, False)
            counts["sft_matches"] += sft.get(metric, False)
            if base_generated and sft_generated:
                paired_scores[stratum][bool(base[metric]), bool(sft[metric])] += 1
        rows.append(
            {
                "case": index + 1,
                "source": case["source"],
                "group": case["group"],
                "scoring": case["scoring"],
                "history": history,
                "message_index": message_index,
                "base": base,
                "sft": sft,
            }
        )
    summary = []
    for (group, history, scoring, bucket), counts in summaries.items():
        row = {
            "group": group, "history": history, "scoring": scoring, "turn": bucket, **counts,
            "turn_outcomes": outcomes[group, history, scoring, bucket],
            "generation_metrics": {
                name: metrics.report()
                for name, metrics in generation_metrics[group, history, scoring, bucket].items()
            },
        }
        if scoring != "review":
            metric = "exact_match" if scoring == "exact" else "verifier_accuracy"
            row[f"base_{metric}"] = counts["base_matches"] / counts["turns"]
            row[f"sft_{metric}"] = counts["sft_matches"] / counts["turns"]
            row["delta"] = (counts["sft_matches"] - counts["base_matches"]) / counts["turns"]
            pairs = paired_scores[group, history, scoring, bucket]
            paired = counts["paired_generated"]
            improved, regressed = pairs[False, True], pairs[True, False]
            row["paired_score"] = {
                "both_correct": pairs[True, True],
                "both_incorrect": pairs[False, False],
                "improved": improved,
                "regressed": regressed,
                "delta": (improved - regressed) / paired if paired else None,
            }
        summary.append(row)
    rows.flush()
    return summary, rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dialogue-quality", action="store_true",
        help="report lexical near matches between local train, validation and test data",
    )
    parser.add_argument("--sft-model-tag", required=True)
    parser.add_argument(
        "--sft-model-step", type=parse_checkpoint_step, default="best",
        help="authenticated SFT optimizer step; defaults to best validation checkpoint",
    )
    parser.add_argument(
        "--sft-audit", type=Path, help="required for checkpoint-bound local SFT data"
    )
    parser.add_argument(
        "--sft-mixture-config", type=Path, help="override the recorded mixture config path"
    )
    parser.add_argument(
        "--test",
        nargs=3,
        metavar=("GROUP", "SCORING", "PATH"),
        action="append",
        required=True,
        help="repeat for paraphrase, novel, and multi_turn; scoring is exact, math (numeric verifier), or review",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--test-text-profile", choices=TEXT_PROFILES, default=DEFAULT_SFT_TEXT_PROFILE
    )
    parser.add_argument("--device-type", choices=("cpu", "cuda", "mps"), default="cpu")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--generation-profile", choices=GENERATION_PROFILES, default="greedy")
    args = parser.parse_args(argv)
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    if any(group not in GROUPS or scoring not in SCORING for group, scoring, _ in args.test):
        parser.error("--test requires a valid group and scoring method")

    audit = None
    train_sources, val_sources = [], []
    if args.sft_audit:
        audit = strict_json_loads(args.sft_audit.read_bytes(), source=args.sft_audit)
        if (
            not isinstance(audit, dict)
            or audit.get("schema") != AUDIT_SCHEMA
            or audit.get("ok") is not True
        ):
            parser.error("--sft-audit must be a passing SFT data audit")
        train_sources = audit["train"]["source_formats"]
        val_sources = audit["val"]["source_formats"] if audit.get("val") else []
    paths = [Path(path).resolve() for _, _, path in args.test]
    input_dirs = [Path(source["path"]).resolve() for source in train_sources + val_sources] + paths
    output = args.output.resolve()
    ensure_distinct_paths(
        {
            "output": args.output,
            **({"audit": args.sft_audit} if args.sft_audit else {}),
            **({"mixture config": args.sft_mixture_config} if args.sft_mixture_config else {}),
            **{f"input {index}": path for index, path in enumerate(input_dirs)},
        }
    )
    if any(path.is_dir() and output.is_relative_to(path) for path in input_dirs):
        parser.error("output must be outside input data directories")
    validate_output_target(args.output)

    with (open_dialogue_diagnostics() if args.dialogue_quality else nullcontext()) as diagnostics:
        train = audit_sources("train", train_sources, diagnostics) if audit is not None else None
        validation = audit_sources("val", val_sources, diagnostics) if val_sources else None
        test = audit_split(
            "test", paths, text_profiles=[args.test_text_profile] * len(paths),
            dialogue_diagnostics=diagnostics,
        )
        quality = diagnostics.report() if diagnostics is not None else None
    for report in (train, validation, test):
        if report is not None and (
            report["invalid_records"] or (report is test and not report["valid_records"])
        ):
            parser.error(f"invalid or empty {report['name']} split: {report['errors'][:3]}")
    if test["duplicate_conversations"]:
        parser.error("final test contains duplicate conversations")
    case_config = {
        str(path): (group, scoring)
        for path, (group, scoring, _) in zip(paths, args.test, strict=True)
    }
    cases = DiskRows()
    case_plan = []
    for row in test["_rows"]:
        group, scoring = case_config[row["source"].rsplit(":", 1)[0]]
        assistant_turns = sum(message["role"] == "assistant" for message in row["messages"])
        if (group == "multi_turn" and assistant_turns < 2) or (
            group != "multi_turn" and assistant_turns != 1
        ):
            parser.error(f"{row['source']}: {group} has an incompatible number of assistant turns")
        cases.append({**row, "group": group, "scoring": scoring})
        case_plan.append((group, scoring))
    cases.flush()

    device = torch.device(args.device_type)
    sft_args = {"phase": "eval", "model_tag": args.sft_model_tag, "step": args.sft_model_step}
    model, tokenizer, metadata = load_model("sft", device, **sft_args)
    sft_reference = require_checkpoint(metadata)
    tokenizer_fingerprint = metadata.get(TOKENIZER_FINGERPRINT_KEY)
    if not tokenizer_fingerprint or (
        args.sft_model_step == "best" and (
            not metadata.get(RESOLVED_BEST_VERSION_KEY) or metadata.get("checkpoint_kind") != "best"
        )
    ):
        raise ValueError("comparison requires an authenticated SFT checkpoint and tokenizer")
    contract = metadata.get("training_contract")
    budget = None
    if contract is not None:
        validate_training_contract_integrity(contract)
        budget = {
            "optimizer_steps": metadata.get("completed_updates"),
            "nominal_training_tokens": metadata.get("loop_state", {}).get("total_training_tokens_seen"),
            "model_config": metadata.get("model_config"),
            "configuration": contract["configuration"],
            "runtime": {
                key: contract["runtime"].get(key)
                for key in (
                    "compute_dtype", "device_type", "world_size", "grad_accum_steps",
                    "tokenizer_fingerprint", "lr_schedule_schema", "attention_backend",
                )
            },
        }
    article_holdout = verify_holdout(metadata, audit, train, validation, test, args.sft_mixture_config)
    sft_context = model.config.sequence_len
    best_version = metadata.get(RESOLVED_BEST_VERSION_KEY)
    del model, tokenizer

    model, tokenizer, base_reference = load_parent(metadata, device, tokenizer_fingerprint)
    context_limit = min(sft_context, model.config.sequence_len)
    settings = {"context_limit": context_limit, "max_new_tokens": args.max_new_tokens}
    base_turns = evaluate_cases(model, tokenizer, cases, generation_profile=args.generation_profile, **settings)
    del model, tokenizer

    model, tokenizer, reloaded = load_model("sft", device, **sft_args)
    if (
        require_checkpoint(reloaded) != sft_reference
        or reloaded.get(RESOLVED_BEST_VERSION_KEY) != best_version
        or reloaded.get(TOKENIZER_FINGERPRINT_KEY) != tokenizer_fingerprint
    ):
        raise ValueError("SFT checkpoint changed during the comparison")
    sft_turns = evaluate_cases(model, tokenizer, cases, generation_profile=args.generation_profile, **settings)
    summary, turns = paired_report(cases, base_turns, sft_turns)
    atomic_write_json_with_rows(
        args.output,
        {
            "schema": "nanochat.sft_final_comparison.v1",
            "base_checkpoint": base_reference,
            "sft_checkpoint": sft_reference,
            "sft_best_version": best_version,
            "sft_validation_bpb": metadata.get("val_bpb"),
            "tokenizer_fingerprint": tokenizer_fingerprint,
            "sft_data_contract": metadata["sft_data_contract"],
            "sft_training_budget": budget,
            "sft_supervised_training_tokens": metadata.get("loop_state", {}).get("supervised_training_tokens"),
            "test_fingerprint": test["content_fingerprint"],
            "test_article_isolation": article_holdout,
            "test_text_profile": args.test_text_profile,
            **({"dialogue_quality": quality} if quality is not None else {}),
            "test_plan_fingerprint": digest(
                stable_json(
                    [
                        test["content_fingerprint"],
                        case_plan,
                    ]
                )
            ),
            "generation": {
                **GENERATION_PROFILES[args.generation_profile],
                **settings,
                "assistant_prefill_mode": ASSISTANT_PREFILL_MODE,
            },
            "device_type": args.device_type,
            "summary": summary,
        },
        "turns",
        turns,
    )
    paired = sum(row["paired_generated"] for row in summary)
    print(
        f"Generated both responses for {paired}/{len(turns)} planned assistant turns "
        f"across {len(cases)} test cases. Report: {args.output}"
    )
    return 0 if paired else 1


if __name__ == "__main__":
    raise SystemExit(main())
