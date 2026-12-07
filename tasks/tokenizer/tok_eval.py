"""
Evaluate tokenizer compression and roundtrip behavior on fixed probes and data shards.
"""

import argparse
import hashlib
import random
from dataclasses import dataclass
from pathlib import Path

import pyarrow.parquet as pq

from nanochat.data_loaders.dataset import (
    list_parquet_files,
    select_parquet_paths,
)
from nanochat.fingerprints import (
    canonical_json_sha256,
    canonical_report_fingerprint,
)
from nanochat.report_artifacts import (
    atomic_write_json,
    ensure_distinct_paths,
    validate_output_target,
)
from nanochat.tokenizer.tokenizer import (
    load_tokenizer_from_dir,
    count_han_chars,
    math_context_report,
    resolve_tokenizer_dir,
)

REPORT_SCHEMA = "nanochat.tokenizer_eval.v4"
MAX_DATASET_EVAL_DOCUMENTS = 1024
MAX_DATASET_EVAL_CHARS = 2_000_000


@dataclass(frozen=True)
class EvalText:
    name: str
    group: str
    text: str


ZH_EVAL_TEXTS = [
    EvalText(
        "zh_news",
        "zh",
        "国务院新闻办公室今天举行发布会，介绍人工智能产业发展情况。",
    ),
    EvalText(
        "zh_dialogue",
        "zh",
        "用户：帮我总结这段话。\n助手：可以，请把原文发给我。",
    ),
    EvalText(
        "zh_tech",
        "zh",
        "nanochat 的 tokenizer 使用 byte-level BPE，并通过 tiktoken 执行推理编码。",
    ),
    EvalText(
        "zh_mixed",
        "zh",
        "我在 Windows + WSL 上运行 uv run python -m scripts.tokenizer.tok_train，结果 vocab_size 是 32768。",
    ),
    EvalText(
        "zh_domain",
        "zh",
        "训练中文分词器时，需要平衡压缩率、可逆性、词表大小和下游 val_bpb。",
    ),
]


# Random text I got from a random website this morning
NEWS_TEXT = r"""
(Washington, D.C., July 9, 2025)- Yesterday, Mexico’s National Service of Agro-Alimentary Health, Safety, and Quality (SENASICA) reported a new case of New World Screwworm (NWS) in Ixhuatlan de Madero, Veracruz in Mexico, which is approximately 160 miles northward of the current sterile fly dispersal grid, on the eastern side of the country and 370 miles south of the U.S./Mexico border. This new northward detection comes approximately two months after northern detections were reported in Oaxaca and Veracruz, less than 700 miles away from the U.S. border, which triggered the closure of our ports to Mexican cattle, bison, and horses on May 11, 2025.

While USDA announced a risk-based phased port re-opening strategy for cattle, bison, and equine from Mexico beginning as early as July 7, 2025, this newly reported NWS case raises significant concern about the previously reported information shared by Mexican officials and severely compromises the outlined port reopening schedule of five ports from July 7-September 15. Therefore, in order to protect American livestock and our nation’s food supply, Secretary Rollins has ordered the closure of livestock trade through southern ports of entry effective immediately.

“The United States has promised to be vigilant — and after detecting this new NWS case, we are pausing the planned port reopening’s to further quarantine and target this deadly pest in Mexico. We must see additional progress combatting NWS in Veracruz and other nearby Mexican states in order to reopen livestock ports along the Southern border,” said U.S. Secretary of Agriculture Brooke L. Rollins. “Thanks to the aggressive monitoring by USDA staff in the U.S. and in Mexico, we have been able to take quick and decisive action to respond to the spread of this deadly pest.”
""".strip()

KOREAN_TEXT = r"""
정직한 사실 위에, 공정한 시선을 더하다
Herald Korea Times

헤럴드코리아타임즈는 정치, 경제, 사회, 문화 등 한국 사회 전반의 주요 이슈를 심도 있게 다루는 종합 온라인 신문사입니다.

우리는 단순히 뉴스를 전달하는 것이 아니라, 사실(Fact)에 기반한 양측의 시각을 균형 있게 조명하며, 독자 여러분이 스스로 판단할 수 있는 ‘정보의 균형’을 제공합니다.

한국 언론의 오랜 문제로 지적되어 온 정치적 편향, 이념적 왜곡에서 벗어나
오직 정직함과 공정함을 원칙으로 삼는 언론을 지향합니다.
어느 한쪽의 주장만을 확대하거나 감추지 않고,
**모든 쟁점에 대해 ‘무엇이 쟁점인지’, ‘누가 무엇을 주장하는지’, ‘사실은 무엇인지’**를 명확히 전달하는 데 집중합니다.
""".strip()

CODE_TEXT = r"""
class BasicTokenizer(Tokenizer):

    def __init__(self):
        super().__init__()

    def train(self, text, vocab_size, verbose=False):
        assert vocab_size >= 256
        num_merges = vocab_size - 256

        # input text preprocessing
        text_bytes = text.encode("utf-8") # raw bytes
        ids = list(text_bytes) # list of integers in range 0..255

        # iteratively merge the most common pairs to create new tokens
        merges = {} # (int, int) -> int
        vocab = {idx: bytes([idx]) for idx in range(256)} # int -> bytes
        for i in range(num_merges):
            # count up the number of times every consecutive pair appears
            stats = get_stats(ids)
            # find the pair with the highest count
            pair = max(stats, key=stats.get)
            # mint a new token: assign it the next available id
            idx = 256 + i
            # replace all occurrences of pair in ids with idx
            ids = merge(ids, pair, idx)
            # save the merge
            merges[pair] = idx
            vocab[idx] = vocab[pair[0]] + vocab[pair[1]]
            # prints
            if verbose:
                print(f"merge {i+1}/{num_merges}: {pair} -> {idx} ({vocab[idx]}) had {stats[pair]} occurrences")
""".strip()

MATH_TEXT = r"""
\documentclass[12pt]{article}
\usepackage{amsmath,amsthm,amssymb}
\usepackage[margin=1in]{geometry}

\newtheorem{theorem}{Theorem}
\newtheorem*{remark}{Remark}

\begin{document}

\begin{center}
{\Large A Cute Identity: The Sum of Cubes is a Square}
\end{center}

\begin{theorem}
For every integer $n \ge 1$,
\[
\sum_{k=1}^{n} k^{3} \;=\; \left(\frac{n(n+1)}{2}\right)^{2}.
\]
\end{theorem}

\begin{proof}[Proof 1 (Induction)]
Let $S(n) = \sum_{k=1}^{n} k^3$. For $n=1$, $S(1)=1=(1\cdot 2/2)^2$, so the base case holds.

Assume $S(n)=\big(\tfrac{n(n+1)}{2}\big)^2$ for some $n\ge 1$.
Then
\[
S(n+1)
= S(n) + (n+1)^3
= \left(\frac{n(n+1)}{2}\right)^2 + (n+1)^3.
\]
Factor out $(n+1)^2$:
\[
S(n+1)
= (n+1)^2\left( \frac{n^2}{4} + (n+1) \right)
= (n+1)^2\left( \frac{n^2 + 4n + 4}{4} \right)
= (n+1)^2\left( \frac{(n+2)^2}{4} \right).
\]
Thus
\[
S(n+1)=\left(\frac{(n+1)(n+2)}{2}\right)^2,
\]
which matches the claimed formula with $n$ replaced by $n+1$. By induction, the identity holds for all $n\ge 1$.
\end{proof}

\begin{proof}[Proof 2 (Algebraic telescoping)]
Recall the binomial identity
\[
(k+1)^4 - k^4 = 4k^3 + 6k^2 + 4k + 1.
\]
Summing both sides from $k=0$ to $n$ telescopes:
\[
(n+1)^4 - 0^4
= \sum_{k=0}^{n}\big(4k^3 + 6k^2 + 4k + 1\big)
= 4\sum_{k=1}^{n}k^3 + 6\sum_{k=1}^{n}k^2 + 4\sum_{k=1}^{n}k + (n+1).
\]
Using the standard sums
\[
\sum_{k=1}^{n}k = \frac{n(n+1)}{2}
\quad\text{and}\quad
\sum_{k=1}^{n}k^2 = \frac{n(n+1)(2n+1)}{6},
\]
solve for $\sum_{k=1}^{n}k^3$ to get
\[
\sum_{k=1}^{n}k^3 = \left(\frac{n(n+1)}{2}\right)^2.
\]
\end{proof}

\begin{remark}
Geometrically, the identity says: ``adding up $1^3,2^3,\dots,n^3$ builds a perfect square’’—namely the square of the $n$th triangular number. This is why one sometimes calls it the \emph{sum-of-cubes is a square} phenomenon.
\end{remark}

\end{document}
""".strip()

SCIENCE_TEXT = r"""
Photosynthesis is a photochemical energy transduction process in which light-harvesting pigment–protein complexes within the thylakoid membranes of oxygenic phototrophs absorb photons and initiate charge separation at the reaction center, driving the linear electron transport chain from water to NADP⁺ via photosystem II, the cytochrome b₆f complex, and photosystem I, concomitantly generating a trans-thylakoid proton motive force utilized by chloroplastic ATP synthase. The light-dependent reactions produce ATP and NADPH, which fuel the Calvin–Benson–Bassham cycle in the stroma, wherein ribulose-1,5-bisphosphate is carboxylated by ribulose-1,5-bisphosphate carboxylase/oxygenase (RuBisCO) to form 3-phosphoglycerate, subsequently reduced and regenerated through a series of enzymatic steps, enabling net assimilation of CO₂ into triose phosphates and ultimately carbohydrates. This process is tightly regulated by photoprotective mechanisms, redox feedback, and metabolite flux, representing a central biochemical pathway coupling solar energy capture to the biosphere’s primary productivity.
""".strip()

FIXED_EVAL_TEXTS = [
    *ZH_EVAL_TEXTS,
    EvalText("news", "en", NEWS_TEXT),
    EvalText("korean", "ko", KOREAN_TEXT),
    EvalText("code", "code", CODE_TEXT),
    EvalText("math", "math", MATH_TEXT),
    EvalText("science", "science", SCIENCE_TEXT),
]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Evaluate tokenizer compression and roundtrip behavior"
    )
    parser.add_argument(
        "--skip-dataset",
        action="store_true",
        help="Evaluate only fixed probe texts; useful before downloading ClimbMix shards.",
    )
    parser.add_argument("--tokenizer-type", choices=("bpe", "word"))
    parser.add_argument(
        "--tokenizer-dir", type=str, default="", help="Explicit tokenizer artifact directory"
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="",
        help="Explicit ClimbMix-layout parquet directory for data probes",
    )
    parser.add_argument(
        "--output", type=str, default="", help="Write machine-readable JSON metrics"
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="replace an existing report atomically"
    )
    parser.add_argument(
        "--require-math-context",
        action="store_true",
        help="Make the optional math atomic/context capability a required, exit-code-bearing check",
    )
    args = parser.parse_args(argv)
    if not args.skip_dataset and not args.data_dir:
        parser.error("specify --data-dir or use --skip-dataset for fixed probes only")
    return args


def iter_evaluation_documents(path):
    path = Path(path)
    if path.suffix in {".txt", ".text"}:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                yield line.rstrip("\r\n")
    elif path.suffix == ".parquet":
        with pq.ParquetFile(path) as reader:
            if "text" not in reader.schema_arrow.names:
                raise ValueError(f"{path} must contain a text column")
            for batch in reader.iter_batches(batch_size=64, columns=["text"]):
                yield from batch.column(0).to_pylist()
    else:
        raise ValueError(f"{path} must be .parquet, .txt, or .text")


def sample_evaluation_documents(paths, *, seed, max_chars):
    """Sample nonblank documents across all sources using a bounded reservoir."""
    rng = random.Random(seed)
    sampled = []
    seen = 0
    for path in sorted(map(Path, paths)):
        for text in iter_evaluation_documents(path):
            if not isinstance(text, str):
                raise ValueError(f"{path} contains non-string evaluation text")
            if not text or text.isspace():
                continue
            seen += 1
            index = rng.randrange(seen)
            if len(sampled) < MAX_DATASET_EVAL_DOCUMENTS:
                sampled.append(text[:min(8192, max_chars)])
            elif index < MAX_DATASET_EVAL_DOCUMENTS:
                sampled[index] = text[:min(8192, max_chars)]
    rng.shuffle(sampled)
    documents = []
    remaining = max_chars
    for text in sampled:
        if remaining == 0:
            break
        documents.append(text[:remaining])
        remaining -= len(documents[-1])
    return documents


def _sample_split_documents(paths, *, seed):
    return sample_evaluation_documents(paths, seed=seed, max_chars=MAX_DATASET_EVAL_CHARS)


def dataset_eval_texts(data_dir):
    paths = list_parquet_files(data_dir)
    train_docs = _sample_split_documents(
        select_parquet_paths(paths, "train"),
        seed=0x544F4B,
    )
    val_docs = _sample_split_documents(
        select_parquet_paths(paths, "val"),
        seed=0x56414C,
    )
    return [
        EvalText(f"climbmix-{split}:{index}", group, text)
        for split, group, documents in (
            ("train", "train_data", train_docs),
            ("val", "validation_data", val_docs),
        )
        for index, text in enumerate(documents, 1)
    ]


def _text_sha256(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def evaluation_data_fingerprint(eval_texts):
    """Bind a report to the exact named texts and their evaluation roles."""
    return canonical_json_sha256(
        [
            {
                "name": item.name,
                "group": item.group,
                "text_sha256": _text_sha256(item.text),
                "bytes": len(item.text.encode("utf-8")),
                "chars": len(item.text),
            }
            for item in eval_texts
        ],
        ensure_ascii=False,
    )


def evaluate_text_with_ids(tokenizer, eval_text):
    """Evaluate one text and return both report metrics and the encoded ids."""
    encoded = tokenizer.encode_ordinary(eval_text.text)
    decoded = tokenizer.decode(encoded)
    expected_text = eval_text.text
    if decoded != expected_text:
        raise RuntimeError(f"Tokenizer roundtrip failed for {eval_text.name}")
    tokens = len(encoded)
    if tokens == 0:
        raise RuntimeError(f"Tokenizer produced zero tokens for {eval_text.name}")
    byte_count = len(expected_text.encode("utf-8"))
    char_count = len(expected_text)
    han_count = count_han_chars(expected_text)
    raw_text_sha256 = _text_sha256(eval_text.text)
    row = {
        "name": eval_text.name,
        "group": eval_text.group,
        "raw_text_sha256": raw_text_sha256,
        "bytes": byte_count,
        "chars": char_count,
        "han_chars": han_count,
        "tokens": tokens,
        "bytes_per_token": byte_count / tokens,
        "chars_per_token": char_count / tokens,
        "han_chars_per_token": han_count / tokens,
    }
    return row, encoded


def evaluate_text(tokenizer, eval_text):
    """Evaluate one text without exposing token ids in the report payload."""
    row, _encoded = evaluate_text_with_ids(tokenizer, eval_text)
    return row


def token_fragment_diagnostics(tokenizer, evaluated_items):
    """Measure byte-token and invalid UTF-8 piece rates from encoded ids."""
    base_byte_tokens = 0
    total_tokens = 0
    utf8_fragment_tokens = 0
    utf8_fragments_by_group = {}
    for eval_text, ids in evaluated_items:
        total_tokens += len(ids)
        base_byte_tokens += sum(1 for token_id in ids if 0 <= token_id < 256)
        group = utf8_fragments_by_group.setdefault(
            eval_text.group, {"tokens": 0, "total_tokens": 0}
        )
        group["total_tokens"] += len(ids)
        for token_id in ids:
            piece = tokenizer.decode_single_token_bytes(token_id)
            try:
                piece.decode("utf-8")
            except UnicodeDecodeError:
                utf8_fragment_tokens += 1
                group["tokens"] += 1
    for group in utf8_fragments_by_group.values():
        group["rate"] = group["tokens"] / group["total_tokens"] if group["total_tokens"] else 0.0
    return {
        "base_byte_tokens": {
            "tokens": base_byte_tokens,
            "total_tokens": total_tokens,
            "rate": base_byte_tokens / total_tokens if total_tokens else 0.0,
        },
        "utf8_fragment_tokens": {
            "tokens": utf8_fragment_tokens,
            "total_tokens": total_tokens,
            "rate": utf8_fragment_tokens / total_tokens if total_tokens else 0.0,
            "by_group": utf8_fragments_by_group,
        },
    }


def summarize(rows):
    groups = {}
    for row in rows:
        group = groups.setdefault(
            row["group"], {"bytes": 0, "chars": 0, "han_chars": 0, "tokens": 0}
        )
        group["bytes"] += row["bytes"]
        group["chars"] += row["chars"]
        group["han_chars"] += row["han_chars"]
        group["tokens"] += row["tokens"]
    return [
        {
            "group": group_name,
            "bytes": totals["bytes"],
            "chars": totals["chars"],
            "han_chars": totals["han_chars"],
            "tokens": totals["tokens"],
            "bytes_per_token": totals["bytes"] / totals["tokens"],
            "chars_per_token": totals["chars"] / totals["tokens"],
            "han_chars_per_token": totals["han_chars"] / totals["tokens"],
        }
        for group_name, totals in sorted(groups.items())
        if totals["tokens"] > 0
    ]


def print_rows(rows):
    print("\nTokenizer compression by text:")
    print("=" * 96)
    print(
        f"{'Name':<16} {'Group':<8} {'Bytes':>9} {'Chars':>9} {'Han':>7} "
        f"{'Tokens':>9} {'B/Tok':>8} {'C/Tok':>8} {'Han/Tok':>8}"
    )
    print("-" * 96)
    for row in rows:
        print(
            f"{row['name']:<16} {row['group']:<8} {row['bytes']:>9} {row['chars']:>9} "
            f"{row['han_chars']:>7} {row['tokens']:>9} {row['bytes_per_token']:>8.2f} "
            f"{row['chars_per_token']:>8.2f} {row['han_chars_per_token']:>8.2f}"
        )


def print_summary(rows):
    print("\nTokenizer compression by group:")
    print("=" * 83)
    print(
        f"{'Group':<8} {'Bytes':>9} {'Chars':>9} {'Han':>7} {'Tokens':>9} {'B/Tok':>8} {'C/Tok':>8} {'Han/Tok':>8}"
    )
    print("-" * 83)
    for row in summarize(rows):
        print(
            f"{row['group']:<8} {row['bytes']:>9} {row['chars']:>9} {row['han_chars']:>7} "
            f"{row['tokens']:>9} {row['bytes_per_token']:>8.2f} {row['chars_per_token']:>8.2f} "
            f"{row['han_chars_per_token']:>8.2f}"
        )


def print_token_diagnostics(diagnostics):
    base = diagnostics["base_byte_tokens"]
    fragments = diagnostics["utf8_fragment_tokens"]
    print("\nTokenizer byte-piece diagnostics:")
    print("=" * 83)
    print(f"base_byte_tokens={base['tokens']}/{base['total_tokens']} rate={base['rate']:.4f}")
    print(
        f"utf8_fragment_tokens={fragments['tokens']}/{fragments['total_tokens']} "
        f"rate={fragments['rate']:.4f}"
    )
    if fragments["by_group"]:
        print(f"{'Group':<8} {'Fragments':>10} {'Tokens':>10} {'Rate':>8}")
        print("-" * 83)
        for group, row in sorted(fragments["by_group"].items()):
            print(f"{group:<8} {row['tokens']:>10} {row['total_tokens']:>10} {row['rate']:>8.4f}")


def main(argv=None):
    args = parse_args(argv)
    tokenizer_dir = resolve_tokenizer_dir(
        args.tokenizer_dir or None, tokenizer_type=args.tokenizer_type
    )
    tokenizer_dir = str(Path(tokenizer_dir).resolve())
    if args.output:
        paths = {
            "tokenizer directory": tokenizer_dir,
            "report output": args.output,
        }
        tokenizer_path = Path(tokenizer_dir)
        if tokenizer_path.is_dir():
            for index, path in enumerate(sorted(tokenizer_path.iterdir())):
                if path.is_file():
                    paths[f"tokenizer input file {index}"] = path
        if not args.skip_dataset:
            data_dir = Path(args.data_dir).expanduser()
            paths["dataset directory"] = data_dir
            for index, path in enumerate(list_parquet_files(str(data_dir))):
                paths[f"dataset input shard {index}"] = path
        ensure_distinct_paths(paths)
        validate_output_target(args.output, overwrite=args.overwrite)
    tokenizer = load_tokenizer_from_dir(tokenizer_dir)[0]
    print("\nVocab sizes:")
    print(f"Ours: {tokenizer.get_vocab_size()}")

    eval_texts = list(FIXED_EVAL_TEXTS)
    if not args.skip_dataset:
        eval_texts.extend(dataset_eval_texts(args.data_dir))

    evaluated = [evaluate_text_with_ids(tokenizer, item) for item in eval_texts]
    rows = [row for row, _ids in evaluated]
    token_diagnostics = token_fragment_diagnostics(
        tokenizer,
        [(item, ids) for item, (_row, ids) in zip(eval_texts, evaluated, strict=True)],
    )
    context = math_context_report(tokenizer)
    print_rows(rows)
    print_summary(rows)
    print_token_diagnostics(token_diagnostics)
    print("\nMath diagnostic:")
    print(
        f"ok={context['ok']} atomic={context['atomic_characters']}/{context['required_characters']} "
        f"failed_probes={len(context['failed_probes'])}"
    )
    tokenizer_identity = tokenizer.semantic_fingerprint
    if not isinstance(tokenizer_identity, str):
        raise RuntimeError("loaded tokenizer has no authenticated semantic fingerprint")
    eval_data_identity = evaluation_data_fingerprint(eval_texts)
    checks = {}
    if not args.skip_dataset:
        groups = {row["group"] for row in rows}
        checks["train_and_validation_data_present"] = {
            "train_data",
            "validation_data",
        }.issubset(groups)
    if args.require_math_context:
        checks["math_context"] = context.get("ok") is True
    payload = {
        "schema": REPORT_SCHEMA,
        "ok": all(checks.values()),
        "evaluation_completed": True,
        "roundtrip_passed": True,
        "quality_gate_passed": None,
        "checks": checks,
        "invariants": {
            "roundtrip": "fail_fast",
            "non_empty_tokenization": "fail_fast",
        },
        "capability_requirements": {
            "math_context": args.require_math_context,
        },
        "tokenizer_dir": tokenizer_dir,
        "tokenizer_fingerprint": tokenizer_identity,
        "evaluation_data_fingerprint": eval_data_identity,
        "vocab_size": tokenizer.get_vocab_size(),
        "rows": rows,
        "summary": summarize(rows),
        **token_diagnostics,
        "math_context": context,
    }
    payload["report_fingerprint"] = canonical_report_fingerprint(payload)
    if args.output:
        atomic_write_json(args.output, payload, pretty=True, overwrite=args.overwrite)
    return payload


def cli_main(argv=None):
    return 0 if main(argv)["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(cli_main())
