"""Follow the tool SFT lineage and screen the frozen primary suite in WSL."""
import hashlib
import json
import random
import re
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path

import pyarrow.compute as pc
import pyarrow.parquet as pq

from experiments.tool_call import record, training_pairs
from experiments.stats_cold_start import stats_case
from experiments.tool_cold_start import task
from nanochat.dataloader import _dataset_signature


OUT = Path("outputs")
PILOT = OUT / "scale-pilot"
STAGES = [
    PILOT / "base_checkpoints/nativeep/meta_000002.json",
    PILOT / "chatsft_checkpoints/nativeep/meta_000002.json",
    OUT / "tool_cold_start_confirm/checkpoint/meta_002400.json",
    OUT / "stats_cold_start_ab/checkpoint/meta_002200.json",
    OUT / "stats_cold_start_varied/checkpoint/meta_002400.json",
    OUT / "tool_call_v1/sft/meta_000600.json",
]


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def compact(text):
    return "".join(unicodedata.normalize("NFKC", text).casefold().split())


def scan_corpus(paths, prompts):
    # Arrow applies RE2 to each row. Count a row only once, even for repeats.
    pattern = "|".join(re.escape(compact(p)) for p in prompts)
    rows = hits = 0
    for path in paths:
        for batch in pq.ParquetFile(path, memory_map=True).iter_batches(
                batch_size=128, columns=["text"], use_threads=False):
            col = pc.utf8_lower(pc.utf8_normalize(batch.column(0), form="NFKC"))
            col = pc.replace_substring_regex(col, pattern=r"\s+", replacement="")
            matches = pc.match_substring_regex(col, pattern)
            hits += pc.sum(pc.cast(matches, "int64")).as_py() or 0
            rows += len(col)
    return {"rows_scanned": rows, "rows_with_full_prompt": hits}


def ancestor_pool(varied):
    """Independently replay the seed-57 stats and read demonstration pool."""
    rng = random.Random(57)
    letters = "abcmnpvy"
    names = [a+b for a in letters for b in letters]
    held_paths = [c+c+".csv" for c in letters]
    held_cols = [c+letters[(i+3) % 8] for i,c in enumerate(letters)]
    paths = [n+".csv" for n in names+list(letters) if n+".csv" not in held_paths+["v.csv"]]
    cols = [n for n in names+list(letters) if n not in held_cols+["y"]]
    if varied:
        alphabet = letters+"defg"
        extended = [a+b for a in alphabet for b in alphabet]
        extended.extend(a+b+c for a in letters for b in letters for c in letters)
        fresh_paths = [c+letters[(i+2)%8]+c+".csv" for i,c in enumerate(letters)]
        fresh_cols = [c+letters[(i+6)%8]+c for i,c in enumerate(letters)]
        paths.extend(n+".csv" for n in extended if n+".csv" not in held_paths+fresh_paths)
        cols.extend(n for n in extended if n not in held_cols+fresh_cols)
    for i in range(3600 if varied else 1200):
        path, col = rng.choice(paths), rng.choice(cols)
        if varied and i%4 == 0:
            path = rng.choice([c+".csv" for c in letters if c != "v"])
            col = rng.choice([c for c in letters if c != "y"])
        prompt, env = stats_case(path, col, rng.randrange(10), rng, bool(i%2), varied)
        yield prompt, env, ("stats", path, col, "median")
    yield from read_pool()


def read_pool():
    for i,c in enumerate("abcdefgh"):
        for j in range(8):
            if j in (i, (i+3)%8):
                continue
            for value in range(10):
                path = f"{c}{j}"
                yield *task(path, value), ("read", path)


def current_pool(keys):
    rng = random.Random(324)
    for pair in training_pairs(keys, rng):
        target = pair["positive"]
        yield pair["prompt"], pair["environment"], tuple(target[k] for k in ("tool","path","column","operation"))
    for i in range(96):
        c = "abcdefgh"[i%8]
        j = (i%8 + (1,2,4,5,6,7)[(i//8)%6])%8
        name = f"{c}{j}"
        yield *task(name, rng.randrange(10)), ("read", name)
        prompt, env = stats_case(name+".csv", name, rng.randrange(10), rng, bool(i%2), True)
        yield prompt, env, ("stats", name+".csv", name, "median")


def main():
    chain = []
    for path in STAGES:
        meta = read(path)
        if chain and meta["source_checkpoint_id"] != chain[-1]["checkpoint_id"]:
            raise ValueError(f"Broken checkpoint link at {path}")
        weight = next(item for item in meta["checkpoint_manifest"]["files"]
                      if item["path"].startswith("model_"))
        if sha(path.parent / weight["path"]) != weight["sha256"]:
            raise ValueError(f"Weight digest mismatch at {path}")
        stage = dict(metadata=str(path), metadata_sha256=sha(path),
                     checkpoint_id=meta["checkpoint_id"], weights_sha256=weight["sha256"])
        if path.parent.name == "checkpoint":
            comparison = read(path.parents[1] / "comparison.json")
            if (comparison["source"], comparison["checkpoint_id"]) != (
                    meta["source_checkpoint_id"], meta["checkpoint_id"]):
                raise ValueError("Training report lineage mismatch")
            stage.update(examples=comparison["train_examples"], seed=comparison["seed"])
        chain.append(stage)

    base_paths = sorted(Path("data/base/train").glob("*.parquet"))
    signature = [_dataset_signature(base_paths), [(str(p.resolve()), sha(p)) for p in base_paths]]
    base_digest = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
    base_reference = read(STAGES[0])["dataloader"]["states"][0]["config"]["dataset_signature"]
    root = Path("data/dialogue")
    dialogue = sorted(root.glob("train/*.parquet"))
    digest = hashlib.sha256()
    for path in sorted(dialogue + list(root.glob("val/*.parquet"))):
        name = str(path.relative_to(root)).encode()
        digest.update(len(name).to_bytes(4, "big") + name + path.stat().st_size.to_bytes(8, "big"))
        with path.open("rb") as stream:
            while block := stream.read(1 << 20):
                digest.update(block)
    sft_reference = read(STAGES[1])["sft_resume"]["data_fingerprint"]
    suite = read(OUT / "tool_call_v1/suite.json")
    cases = [c for c in suite["cases"] if c[0] in ("combination", "new_names")]
    chinese = [json.loads(line)["messages"][0]["content"]
               for line in Path("eval/zh_capability_dev_v1.jsonl").read_bytes().splitlines()]
    prompts = [case[1] for case in cases] + chinese
    pool_checks = []
    for rows, expected in zip((read_pool(), ancestor_pool(False), ancestor_pool(True),
                               current_pool(suite["train_keys"])), [s["examples"] for s in chain[2:5]]+[316]):
        pool = list(rows)
        if len(pool) != expected:
            raise ValueError("Reconstructed pool size differs from training report")
        texts = {compact(p) for p, _, _ in pool}
        actions = {action for _, _, action in pool}
        hits = [p for _, p, _, t in cases
                if tuple(t[k] for k in ("tool","path","column","operation")) in actions]
        pool_checks.append(dict(pool_size=len(pool), prompt_hits=[p for p in prompts if compact(p) in texts],
                                equivalent_first_actions=hits, reconstructed_pool_sha256=hashlib.sha256(
                                    json.dumps(pool, sort_keys=True).encode()).hexdigest()))
    pairs = [json.loads(line) for line in (OUT / "tool_call_v1/training_pairs.jsonl").read_bytes().splitlines()]
    def nearest(prompt):
        return max((SequenceMatcher(None, compact(prompt), compact(pair["prompt"])).ratio(), i)
                   for i, pair in enumerate(pairs))

    candidates = []
    for group, prompt, _, target in cases:
        score, index = nearest(prompt)
        candidates.append(dict(group=group, prompt=prompt, nearest_prompt=pairs[index]["prompt"],
                               similarity=score, same_action=pairs[index]["positive"] == target))
    # Fixed rule: same path, column and operation is a semantic match for first calls.
    # Change one field to construct a hard negative with the same task template.
    keys = {tuple(k) for k in suite["train_keys"]}
    variants = {compact(record(key, i, 2)[0]): key for key in keys for i in range(4)}
    positive = negative = 0
    for pair in pairs:
        key = tuple(pair["positive"][k] for k in ("path", "column", "operation"))
        prompt = next(record(key, i, 2)[0] for i in range(4) if record(key, i, 2)[0] != pair["prompt"])
        positive += variants.get(compact(prompt)) == key
        wrong = pair["negatives"]["operation"]
        negative += variants.get(compact(prompt)) == tuple(wrong[k] for k in ("path", "column", "operation"))
    report = dict(chain=chain, base_signature_match=base_digest == base_reference,
                  base_signature=base_digest, base_reference=base_reference,
                  dialogue_signature_match=digest.hexdigest() == sft_reference,
                  dialogue_signature=digest.hexdigest(), dialogue_reference=sft_reference,
                  base_scan=scan_corpus(base_paths, prompts), dialogue_scan=scan_corpus(dialogue, prompts),
                  screened_prompts=len(prompts), supervised_pools=pool_checks, lexical_candidates=candidates,
                  same_template_variant_hits=sum(compact(c[1]) in variants for c in cases),
                  rule_controls=dict(positive=positive, false_positive=negative, total_each=len(pairs)))
    path = OUT / "phase1_tool_sft/ancestry.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k not in ("chain", "lexical_candidates")}))


if __name__ == "__main__":
    main()
