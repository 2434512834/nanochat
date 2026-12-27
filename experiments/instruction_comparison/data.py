"""Freeze raw annotations and one common native checkpoint before training any arm."""

import hashlib
import json
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from nanochat.chat_protocol import chat_protocol_record
from nanochat.checkpoint_manager import build_model, save_checkpoint, tokenizer_sha256
from nanochat.common import resolve_precision_policy
from nanochat.gpt import GPT, GPTConfig
from nanochat.model_config import bind_model_config
from nanochat.reasoning.instruction_normalization import TASKS, phase_id, supervision_rows, validate_annotation
from nanochat.tokenizer import RustBPETokenizer
from nanochat.training_config import DEFAULT_VOCAB_SIZE
from nanochat.training_routes.admission import parse_training_row


GROUPS = ("new_content", "new_form", "both_new", "distractor", "long")
EXAMPLES = {"把ABC复制给我", "请把ABC复制给我"}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8")


def annotations(raw):
    records = []
    for line in raw.decode("utf8").split("\n"):
        if not line.strip():
            continue
        row = parse_training_row(line)
        triple = {k: v for k, v in row.items() if k not in ("template_id", "content_id")}
        validate_annotation(triple)
        for field in ("template_id", "content_id"):
            if field in row and (not isinstance(row[field], str) or not row[field]):
                raise ValueError(f"Invalid {field}")
        records.append(row)
    if not records:
        raise ValueError("Empty annotation split")
    return records


def triple(row):
    return {k: row[k] for k in ("input", "understanding", "answer")}


def validate_splits(splits):
    labels, owners, known_meanings, known_contents, known_templates = {}, {}, set(), set(), set()
    for split, records in splits.items():
        blind = split.startswith("blind/")
        for index, raw in enumerate(records, 1):
            x, meaning, answer = validate_annotation(triple(raw))
            if blind and x in EXAMPLES:
                raise ValueError(f"Regression example in {split}:{index}")
            owner = owners.setdefault(x, split)
            if owner != split:
                raise ValueError(f"Question appears in both {owner} and {split}: line {index}")
            for task, source, target in zip(TASKS, (x, x, meaning), (answer, meaning, answer)):
                if labels.setdefault((task, source), target) != target:
                    raise ValueError(f"Conflicting {task} labels at {split}:{index}")
            content = raw.get("content_id", meaning)
            if split in ("dev", "test") or (blind and split != "blind/new_form"):
                if meaning in known_meanings or content in known_contents:
                    raise ValueError(f"Previously seen execution input/content in {split}:{index}")
            if split in ("blind/new_form", "blind/both_new") and raw.get("template_id") in known_templates:
                raise ValueError(f"Previously seen template in {split}:{index}")
        if split in ("train", "dev"):
            known_meanings.update(r["understanding"] for r in records)
            known_contents.update(r.get("content_id", r["understanding"]) for r in records)
            known_templates.update(r["template_id"] for r in records if "template_id" in r)


def read_split(root, manifest, split):
    raw = (root / "data" / (split+".jsonl")).read_bytes()
    if sha(raw) != manifest["splits"][split]["sha256"]:
        raise ValueError(f"Frozen {split} data changed")
    return annotations(raw)


def read_workbook(raw):
    from openpyxl import load_workbook

    workbook = load_workbook(BytesIO(raw), read_only=True)
    try:
        splits = {}
        for split, prefix in (("train", "训练集"), ("dev", "验证集"), ("test", "测试集")):
            sheets = [name for name in workbook.sheetnames if name == prefix or name.startswith(prefix + "_")]
            if len(sheets) != 1:
                raise ValueError(f"Expected exactly one {prefix} worksheet")
            sheet = workbook[sheets[0]]
            rows = sheet.iter_rows()
            if tuple(cell.value for cell in next(rows, ())) != ("输入", "理解", "输出"):
                raise ValueError(f"Expected 输入 / 理解 / 输出 headers in {sheet.title}")
            records = []
            for index, cells in enumerate(rows, 2):
                if len(cells) != 3:
                    raise ValueError(f"{sheet.title}:{index} must contain three literal text cells")
                question, meaning, answer = cells
                # Excel marks strings starting with "=" as formulas. Recover such an answer only
                # when the two literal fields independently contain the exact raw target.
                literal = {"s", "inlineStr"}
                escaped_target = (answer.data_type == "f" and isinstance(answer.value, str)
                                  and question.data_type in literal and meaning.data_type in literal
                                  and isinstance(question.value, str) and isinstance(meaning.value, str)
                                  and question.value.endswith("：" + answer.value)
                                  and meaning.value.endswith(answer.value))
                if (question.data_type not in literal or meaning.data_type not in literal
                        or (answer.data_type not in literal and not escaped_target)):
                    raise ValueError(f"{sheet.title}:{index} must contain three literal text cells")
                record = dict(zip(("input", "understanding", "answer"), (cell.value for cell in cells)))
                validate_annotation(record)
                records.append(dict(record, content_id=record["answer"]))
            splits[split] = (sheet.title, b"".join(
                (json.dumps(record, ensure_ascii=False) + "\n").encode("utf8") for record in records
            ))
        return splits
    finally:
        workbook.close()


def isolate_workbook_splits(workbook):
    """Keep test intact and drop lower-priority rows sharing a question, meaning, or answer."""
    seen = {field: set() for field in ("input", "understanding", "answer")}
    splits, excluded = {}, {}
    for name in ("test", "dev", "train"):
        records = annotations(workbook[name][1])
        keep = [row for row in records if not any(row[field] in values for field, values in seen.items())]
        excluded[name] = [i for i, row in enumerate(records, 2)
                          if any(row[field] in values for field, values in seen.items())]
        for field, values in seen.items():
            values.update(row[field] for row in records)
        splits[name] = b"".join((json.dumps(row, ensure_ascii=False) + "\n").encode("utf8") for row in keep)
    return splits, excluded


def convert_workbook(args):
    """Export all annotation rows and BASE text, leaving the workbook splits untouched."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    raw = args.xlsx.read_bytes()
    workbook = read_workbook(raw)
    root = args.run.resolve()
    if root.exists():
        raise FileExistsError(root)
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root.parent) as tmp:
        stage = Path(tmp) / "converted"
        stage.mkdir()
        details = {}
        for split, (sheet, data) in workbook.items():
            records = annotations(data)
            (stage / f"{split}.jsonl").write_bytes(data)
            details[split] = dict(sheet=sheet, records=len(records), sha256=sha(data))
            if split != "test":
                folder = stage / "base_data" / ("train" if split == "train" else "val")
                folder.mkdir(parents=True)
                documents = ["\n".join(triple(row).values()) for row in records]
                pq.write_table(pa.table({"text": documents}), folder / "part.parquet")
        write_json(stage / "conversion.json", dict(workbook_sha256=sha(raw), splits=details))
        stage.rename(root)


def prepare(args):
    root = Path(args.run).resolve()
    if root.exists():
        raise FileExistsError(f"Choose a new comparison directory: {root}")
    if (args.parent is None) != (args.parent_step is None):
        raise ValueError("--parent and --parent-step must be supplied together")
    jieba = getattr(args, "jieba", False)
    character = getattr(args, "character", False)
    requested_vocab = getattr(args, "vocab_size", None)
    if args.parent is not None and (jieba or character or requested_vocab is not None):
        raise ValueError("The parent checkpoint already determines the tokenizer")
    workbook_path = getattr(args, "xlsx", None)
    workbook_raw = workbook_path.read_bytes() if workbook_path is not None else None
    workbook = read_workbook(workbook_raw) if workbook_raw is not None else None
    keep_rows = getattr(args, "keep_workbook_rows", False)
    if keep_rows and workbook is None:
        raise ValueError("--keep-workbook-rows requires --xlsx")
    if workbook is not None:
        if keep_rows:
            workbook_splits = {name: data for name, (_, data) in workbook.items()}
            excluded = {name: [] for name in workbook}
        else:
            workbook_splits, excluded = isolate_workbook_splits(workbook)
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root.parent, prefix=".comparison-") as tmp:
        stage = Path(tmp) / "run"
        splits, files = {}, {}
        names = list(workbook) if workbook is not None else ["train", "dev"]
        if workbook is None and not args.smoke:
            names.extend("blind/"+group for group in GROUPS)
        for name in names:
            filename = name+".jsonl"
            raw = workbook_splits[name] if workbook is not None else (args.data_dir / filename).read_bytes()
            splits[name] = annotations(raw)
            dest = stage / "data" / filename
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(raw)
            files[name] = {"sha256": sha(raw), "records": len(splits[name])}
        if not keep_rows:
            validate_splits(splits)
        torch.manual_seed(args.seed)
        if args.parent is None:
            requested_vocab = DEFAULT_VOCAB_SIZE if requested_vocab is None else requested_vocab
            texts = (value for row in splits["train"] for value in triple(row).values())
            tok = RustBPETokenizer.train_from_iterator(
                texts, requested_vocab - 2, jieba=jieba, character=character).with_instruction_tokens()
            cfg = GPTConfig(sequence_len=args.context, vocab_size=tok.get_vocab_size(), n_layer=3, n_embd=96,
                            n_head=3, n_kv_head=1, compute_dtype="float32", text_profile="plain")
            model = GPT(cfg)
            model.init_weights()
            parent_id = None
        else:
            cpu = torch.device("cpu")
            model, tok, parent = build_model(args.parent, args.parent_step, cpu, "train", attention_backend="sdpa",
                                             precision_policy=resolve_precision_policy(cpu, "float32"),
                                             allow_precision_change=True)
            cfg, parent_id = model.config, parent["checkpoint_id"]
        phase_id(tok, "understand")
        if not 1 <= args.context <= cfg.sequence_len:
            raise ValueError("Training context outside the checkpoint context")
        if cfg.attention_variant or cfg.dsa_top_k is not None or cfg.qsa_budget is not None or cfg.use_mla or cfg.dsa_mla:
            raise ValueError("ISN comparison requires a dense MHA/GQA parent")
        for record in splits["train"]:
            for row in supervision_rows(triple(record), TASKS):
                if len(tok.render_conversation(row, allow_empty_assistant=row["task"]=="direct")[0])-1 > args.context:
                    raise ValueError("A training example exceeds --context")
        cfg.compute_dtype = getattr(args, "compute_dtype", "float32")
        save_checkpoint(stage/"initial", 0, model.state_dict(), None,
                        dict(bind_model_config(cfg), step=0, chat_protocol=chat_protocol_record(),
                             source_checkpoint_id=parent_id), tokenizer=tok)
        initial = json.loads((stage/"initial/meta_000000.json").read_text())
        manifest = dict(version=1, seed=args.seed, context=args.context, smoke=args.smoke, splits=files,
                        initial_id=initial["checkpoint_id"], tokenizer_sha256=tokenizer_sha256(tok),
                        initial_sha256=initial["checkpoint_manifest"]["files"][0]["sha256"],
                        parent_id=parent_id, template_ids_complete=all("template_id" in r for rs in splits.values() for r in rs))
        manifest["compute_dtype"] = cfg.compute_dtype
        manifest["tokenizer"] = dict(requested_vocab_size=requested_vocab, actual_vocab_size=tok.get_vocab_size(),
                                     pretokenizer=tok.pretokenizer, understand_token_id=phase_id(tok, "understand"),
                                     execute_token_id=phase_id(tok, "execute"))
        if workbook is not None:
            manifest["workbook"] = dict(sha256=sha(workbook_raw), sheets={name: workbook[name][0] for name in names},
                                        excluded_excel_rows=excluded, kept_all_rows=keep_rows)
        write_json(stage/"manifest.json", manifest)
        stage.rename(root)
