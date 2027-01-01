"""Check the cloud experiment's prepared data and tokenizer before GPU training."""

from collections import Counter
from itertools import islice
import json
from pathlib import Path
import sys
import time

import torch

from data.parquet.quality import sha256_file
from data.session_identity import compact_hash
from nanochat.dataset import parquets_iter_batched
from nanochat.gpt import GPT, GPTConfig
from nanochat.tokenizer import SPECIAL_TOKEN_IDS_V1, RustBPETokenizer, get_token_bytes, tokenizer_sha256
from scripts.minimind_tokenizer_audit import PROBES


def main(work):
    directory = work / "tokenizer"
    tokenizer = RustBPETokenizer.from_directory(directory)
    identity = tokenizer_sha256(tokenizer)
    reload = RustBPETokenizer.from_directory(directory, expected_sha256=identity)
    specials = {word: tokenizer.encode_special(word) for word in SPECIAL_TOKEN_IDS_V1}
    if tokenizer.get_vocab_size() != 6400 or specials != SPECIAL_TOKEN_IDS_V1:
        raise ValueError("Unexpected vocabulary size or control token IDs")
    byte_counts = get_token_bytes(tokenizer=tokenizer)
    saved_bytes = torch.load(directory / "token_bytes.pt", map_location="cpu", weights_only=True)
    if not torch.equal(saved_bytes, byte_counts):
        raise ValueError("Saved token byte lengths differ from the tokenizer")

    heldout = (text for batch in parquets_iter_batched("val", data_dir=work / "base") for text in batch)
    samples = list(islice(heldout, 10_000))
    texts = [*samples, *specials, "\u3000\t\n", "哈" * 4096, *(p for group in PROBES.values() for p in group)]
    batch = tokenizer.encode(texts, num_threads=8)
    if not samples or batch != reload.encode(texts, num_threads=1):
        raise ValueError("Reloaded single-thread and original batch encodings differ")
    frequency = Counter()
    for text, tokens in zip(texts, batch, strict=True):
        if (tokenizer.encode(text) != tokens or tokenizer.decode(tokens) != text
                or "".join(tokenizer.decode_stream(tokens)) != text
                or not set(tokens).isdisjoint(specials.values())):
            raise ValueError("A probe failed batch, UTF-8 stream or control-token isolation")
        frequency.update(tokens)

    comparison = json.loads((work / "tokenizer-comparison.json").read_bytes())
    if comparison["nanochat_sha256"] != identity:
        raise ValueError("The comparison describes a different tokenizer")
    val = {compact_hash(text) for batch in parquets_iter_batched("val", data_dir=work / "base") for text in batch}
    train_ids = set()
    train_rows = 0
    for batch in parquets_iter_batched("train", data_dir=work / "base"):
        keys = {compact_hash(text) for text in batch}
        if keys & val:
            raise ValueError("Base train and validation contain the same normalized text")
        train_rows += len(batch)
        train_ids.update(keys)
    if not train_ids or len(train_ids) <= train_rows / 2:
        raise ValueError("Most Base training rows duplicate normalized content")
    stress = {}
    for name, docs in {
        "empty": [""], "whitespace": [" \t\n" * 10000], "singleton": ["中"],
        "repeated_han": ["哈" * 30000], "repeated_sentence": ["这是重复句子。"] * 5000,
    }.items():
        meaningful = [doc for doc in docs if doc.strip()]
        if not meaningful:
            stress[name] = dict(admitted=False, reason="no_nonwhite_text")
            continue
        start = time.monotonic()
        tiny = RustBPETokenizer.train_from_iterator(meaningful, 6400)
        if tiny.get_vocab_size() == 6400 or tiny.decode(tiny.encode(meaningful[0])) != meaningful[0]:
            raise ValueError(f"Unexpected vocabulary growth or text corruption for {name}")
        stress[name] = dict(admitted=False, reason="insufficient_merges", vocab_size=tiny.get_vocab_size(),
                            unique_documents=len(set(meaningful)), seconds=time.monotonic() - start)
    base = json.loads((work / "base" / "coverage.json").read_bytes())
    sft = json.loads((work / "sft" / "coverage.json").read_bytes())
    if sft["tokenizer_sha256"] != identity or sft["context"] != 768:
        raise ValueError("SFT tokenizer or context does not match the experiment")
    train = sft["coverage"]["train"]
    if not all(any(train.get(kind, {}).get("supervised", 0) for kind in group) for group in (
            ("single_turn", "multi_turn"), ("reasoning", "reasoning_tools"), ("tools", "reasoning_tools"))):
        raise ValueError("Missing required SFT supervision")
    for split, kinds in sft["coverage"].items():
        for kind, counts in kinds.items():
            if sum(sft["prepared_region_target_counts"][split][kind].values()) != counts["supervised"]:
                raise ValueError(f"SFT mask and attribution differ for {split}/{kind}")

    config = GPTConfig(sequence_len=768, vocab_size=6400, n_layer=8, n_head=8, n_kv_head=4, n_embd=768,
                       window_pattern="L", ffn_hidden_dim=2176, ffn_activation="swiglu", text_profile="native",
                       tie_word_embeddings=False)
    with torch.device("meta"):
        model = GPT(config)
    count = sum(p.numel() for p in model.parameters())
    if not 63_000_000 <= count <= 65_000_000:
        raise ValueError(f"The instantiated model has {count:,} parameters")
    launch_source = "source/scripts/minimind_train.py"
    legacy_source = "source/experiments/nanochat_64m_zero_v1/start.sh"
    # Historical receipts can still bind the launcher in the original frozen snapshot.
    if (work / legacy_source).is_file():
        launch_source = legacy_source
    return dict(status="pass", heldout_rows=len(samples), roundtrip_rows=len(texts), used_token_ids=len(frequency),
                tokenizer_sha256=identity, special_ids=specials, parameters=count,
                base_train_rows=train_rows, base_unique_train_rows=len(train_ids), base_unique_val_rows=len(val),
                degenerate_corpus_probes=stress,
                trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                config=dict(vars(config)), base_source=base["source_sha256"], sft_source=sft["source_sha256"],
                bound_files={name: sha256_file(work / name) for name in (
                    "source.tar.gz", "verified.patch", "base-data.sha256", "sft-data.sha256",
                    "source/experiments/nanochat_64m_zero_v1/audit.py", "source/experiments/nanochat_64m_zero_v1/run.py",
                    "source/experiments/nanochat_64m_zero_v1/evaluate.py",
                    launch_source,
                    "tokenizer/training_manifest.json", "tokenizer-comparison.json")})


if __name__ == "__main__":
    path = Path(sys.argv[1])
    report = main(path)
    with (path / "admission.json").open("x", encoding="utf8") as stream:
        json.dump(report, stream, indent=2, default=str)
        stream.write("\n")
