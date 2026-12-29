"""Bind corpus bytes, token order and exact-text split isolation before training."""

from io import BytesIO
import unicodedata

import pyarrow.parquet as pq
import torch

from nanochat.tokenizer import RustBPETokenizer
from nanochat.corpus.fixed_batches import digest, pack
from .evaluation import chinese, DEV_HASH


def normalize(text):
    return "".join(unicodedata.normalize("NFKC", text).casefold().split())


def fingerprint(batch):
    x, y = batch
    return digest(x.numpy().tobytes() + y.numpy().tobytes())


def prepare(root, recipe):
    m, d, t = recipe.model, recipe.data, recipe.training
    sources, seen, splits = {}, set(), {}
    questions = {
        normalize(msg["content"]) for row in chinese() for msg in row["messages"] if msg["role"] == "user"
    }
    # Reserve validation documents first, even if a duplicate also occurs in train.
    for split, limit in (("val", d.val_rows), ("train", d.train_rows)):
        path = root / split / "part-00000.parquet"
        raw = path.read_bytes()
        parquet = pq.ParquetFile(BytesIO(raw))
        if parquet.metadata.num_rows < limit:
            raise ValueError(f"{split} shard has fewer than {limit} rows")
        batch = next(parquet.iter_batches(batch_size=limit, columns=["text"]))
        if len(batch) != limit:
            raise ValueError("Incomplete input batch")
        texts = []
        rejected = 0
        for text in batch.column(0).to_pylist():
            if not isinstance(text, str) or not (key := normalize(text)):
                raise ValueError("Invalid document")
            if any(q in key for q in questions):
                rejected += 1
            elif key not in seen:
                seen.add(key)
                texts.append(text)
        splits[split] = texts
        sources[split] = dict(
            path=str(path.relative_to(root)),
            sha256=digest(raw),
            rows=len(batch),
            unique=len(texts),
            heldout_hits=rejected,
        )
    tok = RustBPETokenizer.train_from_iterator(iter(splits["train"]), m.vocab)
    if tok.get_vocab_size() != m.vocab:
        raise ValueError("Vocabulary size mismatch")
    train = pack(
        tok,
        splits["train"],
        (t.steps * t.accumulation if t.stage == "base" else 1),
        t.micro_batch,
        m.context,
    )
    val = pack(tok, splits["val"], d.val_batches, t.micro_batch, m.context)
    for split, batch in (("train", train), ("val", val)):
        sources[split].update(tokens=fingerprint(batch), targets=int(batch[1].ne(-1).sum()))
    sources.update(tokenizer=digest(tok.to_snapshot_bytes()), dev=DEV_HASH)
    return tok, train, val, sources


def supervised_dev(tok, recipe):
    """Use the same completion mask, entirely separate from training and final tests."""
    pairs = []
    if recipe.evaluation.reasoning:
        from .reasoning import MODES, cases, prompt, target

        pairs.extend((prompt(row, mode), target(row, mode)) for row in cases("dev") for mode in MODES)
    if recipe.evaluation.web:
        from .web_eval import _load, _items, _prompt, _answer

        cases_by_id, corpus = _load()
        pairs.extend((_prompt(row, corpus), _answer(row)) for row in _items(cases_by_id, "dev"))
    x = torch.full((len(pairs), 1, recipe.model.context), tok.get_bos_token_id(), dtype=torch.long)
    y = torch.full_like(x, -1)
    for j, (question, answer) in enumerate(pairs):
        ids, prefix_length = _encode(tok, question, answer, x.size(-1))
        _write_completion(x[j, 0], y[j, 0], ids, prefix_length)
    return x, y


def _encode(tok, question, answer, context):
    prefix = tok.render_next_turn(question)
    ids = prefix + tok.encode(answer) + [tok.encode_special("<|assistant_end|>")]
    if len(ids) - 1 > context:
        raise ValueError(f"SFT example requires {len(ids) - 1} slots, increase context")
    return ids, len(prefix)


def _write_completion(inputs, targets, ids, prefix_length):
    """Shift by one token and keep prompt and padding targets masked."""
    last = len(ids) - 1
    inputs[:last] = torch.tensor(ids[:-1])
    targets[prefix_length - 1 : last] = torch.tensor(ids[prefix_length:])


def supervised(tok, recipe):
    """Mask every prompt and pad. Each optimizer window is normalized by real labels."""
    v, t, m = recipe.evaluation, recipe.training, recipe.model
    examples, excluded = [], set()
    if v.web:
        from .web_eval import training_rows, prompts, score

        for row in training_rows():
            if not score(row["id"], row["answer"])["passed"]:
                raise ValueError("Rejected ungrounded web training row")
            examples.append((row["prompt"], row["answer"]))
        for split in ("test", "dev"):
            excluded.update(normalize(r["prompt"]) for r in prompts(split))
    if v.reasoning:
        from .reasoning import MODES, audit, cases, prompt, target

        audit({s: cases(s) for s in ("train", "dev", "test")})
        examples.extend((prompt(r, mode), target(r, mode)) for r in cases("train") for mode in MODES)
        for split in ("test", "dev"):
            excluded.update(normalize(prompt(r, mode)) for r in cases(split) for mode in MODES)
    if not examples:
        raise ValueError("Supervised stage needs web or reasoning tasks")
    rows = []
    for question, answer in examples:
        if not answer.strip() or not question.strip() or normalize(question) in excluded:
            raise ValueError("Invalid or leaked supervised sample")
        rows.append(_encode(tok, question, answer, m.context))
    shape = (t.steps * t.accumulation, t.micro_batch, m.context)
    x = torch.full(shape, tok.get_bos_token_id(), dtype=torch.long)
    y = torch.full(shape, -1, dtype=torch.long)
    generator = torch.Generator().manual_seed(t.seed)
    order = []
    while len(order) < x.size(0) * t.micro_batch:
        order.extend(torch.randperm(len(rows), generator=generator).tolist())
    for j, (inputs, targets) in enumerate(zip(x.flatten(0, 1), y.flatten(0, 1))):
        ids, prefix_length = rows[order[j]]
        _write_completion(inputs, targets, ids, prefix_length)
    return (x, y), dict(tokens=fingerprint((x, y)), targets=int(y.ne(-1).sum()), available=len(rows))
