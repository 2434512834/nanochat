"""Evaluate frozen GPT representations on labeled per-query candidate lists."""

import argparse
import json
import math
from itertools import groupby
from pathlib import Path

import torch

from nanochat.checkpoint_manager import build_model
from nanochat.readout import pooled_features
from nanochat.training_routes.admission import prompt_key, required_text
from scripts.post_train import read_rows


def _ranking(scores, labels, k):
    """Expected metrics under uniform permutations within equal-score blocks."""
    ranked = sorted(zip(scores, labels, strict=True), key=lambda pair: -pair[0])
    positives = sum(labels)
    hits = dcg = reciprocal = 0.0
    rank = 0
    for _, group in groupby(ranked, key=lambda pair: pair[0]):
        block = [label for _, label in group]
        size, relevant = len(block), sum(block)
        selected = min(size, max(0, k - rank))
        hits += selected * relevant / size
        dcg += relevant / size * sum(1 / math.log2(rank + j + 2) for j in range(selected))
        if relevant and not reciprocal:
            # Probability that all earlier positions in this first positive
            # block were negatives, then this position is a positive.
            remaining = 1.0
            for j in range(size - relevant + 1):
                prob = remaining * relevant / (size - j)
                reciprocal += prob / (rank + j + 1)
                remaining -= prob
        rank += size
        if rank >= k and reciprocal:
            break
    ideal = sum(1 / math.log2(i + 2) for i in range(min(k, positives)))
    return reciprocal, hits / positives, dcg / ideal


def _cases(rows, query_prefix, document_prefix):
    indices, cases, queries = {}, [], set()
    for row in rows:
        query = required_text(row.get("query"), "query")
        key = prompt_key(query)
        if key in queries:
            raise ValueError("Duplicate retrieval query")
        queries.add(key)
        query_id = indices.setdefault(query_prefix + query, len(indices))
        doc_ids, labels, seen = [], [], set()
        for field, label in (("positive", 1), ("negative", 0)):
            texts = row.get(field)
            if not isinstance(texts, list) or not texts:
                raise ValueError(f"Expected nonempty {field} candidate list")
            for text in texts:
                identity = prompt_key(text)
                if identity in seen:
                    raise ValueError("Duplicate or conflicting retrieval candidate")
                seen.add(identity)
                doc_ids.append(indices.setdefault(document_prefix + text, len(indices)))
                labels.append(label)
        cases.append((query_id, doc_ids, labels))
    return indices, cases


def evaluate(
    model, tok, rows, *, k=5, pooling="mean", batch_size=1, dimensions=None, query_prefix="", document_prefix=""
):
    if type(k) is not int or k < 1:
        raise ValueError("Expected a positive retrieval cutoff")
    if dimensions is None:
        dimensions = model.config.n_embd
    if type(dimensions) is not int or not 1 <= dimensions <= model.config.n_embd:
        raise ValueError("Invalid retrieval dimensions")
    indices, cases = _cases(rows, query_prefix, document_prefix)

    def inputs():
        for text in indices:
            ids = tok.encode(text)
            yield ids, 0, len(ids), None

    vectors, _ = pooled_features(model, inputs(), batch_size=batch_size, pooling=pooling)
    # Truncate before normalization. FP64 prevents large finite FP32 vectors
    # from overflowing when computing norms or similarities.
    vectors = vectors[:, :dimensions].double()
    norms = torch.linalg.vector_norm(vectors, dim=1, keepdim=True)
    if (norms == 0).any():
        raise ValueError("Zero retrieval vector")
    vectors /= norms
    results = []
    for query, docs, labels in cases:
        scores = (vectors[docs] @ vectors[query]).tolist()
        results.append(_ranking(scores, labels, k))
    mrr, recall, ndcg = (math.fsum(column) / len(cases) for column in zip(*results))
    return {
        "queries": len(cases),
        "candidates": sum(len(ids) for _, ids, _ in cases),
        "encoded_texts": len(indices),
        "k": k,
        "mrr": mrr,
        "recall_at_k": recall,
        "ndcg_at_k": ndcg,
        "pooling": pooling,
        "dimensions": dimensions,
        "feature_batch_size": batch_size,
        "query_prefix": query_prefix,
        "document_prefix": document_prefix,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--source-step", type=int, required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--pooling", choices=("mean", "last"), default="mean")
    parser.add_argument("--feature-batch-size", type=int, default=1)
    parser.add_argument("--dimensions", type=int)
    parser.add_argument("--query-prefix", default="")
    parser.add_argument("--document-prefix", default="")
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()
    hashes = {}
    rows = read_rows(args.data, hashes)
    model, tok, meta = build_model(args.source_dir, args.source_step, torch.device(args.device), "eval")
    if not meta.get("checkpoint_id"):
        raise ValueError("Retrieval evaluation requires a versioned checkpoint")
    report = evaluate(
        model,
        tok,
        rows,
        k=args.k,
        pooling=args.pooling,
        batch_size=args.feature_batch_size,
        dimensions=args.dimensions,
        query_prefix=args.query_prefix,
        document_prefix=args.document_prefix,
    )
    print(
        json.dumps(
            dict(report, checkpoint_id=meta["checkpoint_id"], data_sha256=hashes[args.data]),
            allow_nan=False,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
