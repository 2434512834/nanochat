"""CPU-only wiring diagnostic. Uses real entry points, never production gates or data."""
import argparse
import json
import os
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import torch

from nanochat.checkpoint_manager import build_model
from eval.fixed_scoring import sha256_file
from scripts.stage_pipeline import run_pipeline
from scripts.training_cycle import publish


def fixture(root):
    def rows_file(name, records):
        path = root / (name + ".jsonl")
        with path.open("x", encoding="utf8") as stream:
            for fields in records:
                print(json.dumps(fields, ensure_ascii=False), file=stream)
        return str(path)

    def row(name, **fields):
        return rows_file(name, [fields])

    for split in ("train", "val"):
        path = root / "data" / split
        path.mkdir(parents=True)
        rows = [dict(text=f"{split} sample number {i}", turns=[f"{split} q{i}", f"answer {i}"])
                for i in range(24)]
        pq.write_table(pa.Table.from_pylist(rows), path/"tiny.parquet", row_group_size=4)
    suite = row("probe", id="one", domain="copy", slice="fixed", metric="exact",
                scoring_rule="literal_v2", family_id="one", origin="authored-dev",
                messages=[dict(role="user", content="X")], answer="Y")
    data = f"--dataset-path={root/'data'}"
    cpu = ["--device-type=cpu", "--attention-backend=sdpa", "--device-batch-size=1",
           "--eval-every=-1", "--sample-every=-1"]
    stages = [
        dict(mode="tokenizer", args=[data, "--vocab-size=280", "--max-chars=300"]),
        dict(mode="base", steps=1, args=[*cpu, data, "--depth=1", "--aspect-ratio=64",
             "--head-dim=64", "--attention=dsa", "--dsa-top-k=4", "--window-pattern=L",
             "--max-seq-len=64", "--ffn-align=64", "--embedding-precision=C",
             "--independent-documents", "--total-batch-size=64", "--packing-buffer-size=4",
             "--eval-tokens=0", "--core-metric-every=-1"]),
        dict(mode="indexer", steps=1, train=row("idx", text="abcdefghij"),
             validation=row("idx_val", text="qrstuvwxyz"), min_mass=.01, initial_k=8),
        dict(mode="sft", steps=1, args=[*cpu[:-1], f"--sft-dataset-path={root/'data'}",
             "--max-seq-len=128", "--total-batch-size=128", "--eval-tokens=128",
             "--chatcore-every=-1", "--min-val-examples=1", "--min-val-targets=1",
             "--min-val-task-examples=1", "--mmlu-epochs=0", "--gsm8k-epochs=0",
             "--isolate-conversations=1", "--reset-conversation-positions=1"])]
    mid = json.loads(Path("runs/mid_training.json").read_bytes())
    mid.update(runtime_args=["--device=cpu"], max_replay_increase=1.,
               replay=row("replay", text="early language"),
               replay_validation=row("retention", text="old knowledge"),
               supervision_budget={})
    paths = {}
    for stage in mid["stages"]:
        name = stage["name"]
        length = 128 if name in ("long", "fusion") else 64
        stage.update(context=length, max_increase=1., train=row(name, text=name * 160),
                     validation=row(name+"_val", text=(name+" held ") * 30),
                     tasks={key: paths[key] for key in stage["tasks"]})
        paths[name] = stage["train"]
        mid["supervision_budget"][name] = dict(target=2, targets_per_window=1, global_windows=2,
                                               train_target=1, min_train_coverage=1)
    for mode in ("cold_start", "distill", "dpo"):
        args = ["--device=cpu"]
        for split in ("train", "validation"):
            prompt = mode + " " + split
            if mode == "dpo":
                # Exercise the real decisive-pair gate on distinct held-out inputs.
                prompts = (["Is two even?"] if split == "train" else
                           ["Is ice cold?", "Is a week seven days?", "Is ten greater than one?"])
                path = rows_file(mode+split, (dict(prompt=q, chosen="yes", rejected="no") for q in prompts))
            else:
                path = row(mode+split, prompt=prompt, teacher="fixture", response="yes",
                           verifier="exact", answer="yes", skill="direct", budget=8)
            args.extend(["--"+split, path])
        stages.append(dict(mode=mode, args=args, steps=1,
                           gates=[dict(split="validation", metric="loss", op="max", value=100)]))
    return dict(version=2, run_dir=str(root/"run"), stages=stages, mid_training=mid,
                evaluations=[dict(suite=suite, sha256=sha256_file(suite), max_new_tokens=2,
                                  min_accuracy=0, max_drop=1, device="cpu")])


def verify(root):
    previous = None
    results = []
    for index in range(1, 14):
        record = json.loads((root/"run"/f"decision-{index}.json").read_bytes())
        assert record["passed"] and record["parent"] == previous
        entry = record["candidate"]
        model, tok, meta = build_model(Path(entry["dir"]), entry["step"], torch.device("cpu"), "eval")
        assert entry["checkpoint_id"] == meta["checkpoint_id"]
        if previous:
            parent = (meta.get("indexer_parent") or meta.get("sft_parent_id")
                      or meta["stage_training"]["source"]["checkpoint_id"])
            assert parent == previous["checkpoint_id"]
            changed = sum(not torch.equal(old[k], v) for k, v in model.state_dict().items() if k in old)
            assert changed, entry
        else:
            changed = None
        results.append(dict(name=entry.get("name", entry["mode"]), changed_tensors=changed,
                            checkpoint_id=entry["checkpoint_id"], scores=entry["scores"]))
        previous, old = entry, model.state_dict()
    ids = tok.render_for_completion({"messages":[{"role":"user","content":"X"},
                                                 {"role":"assistant","content":""}]})
    generated = list(model.generate(ids, max_tokens=4, temperature=0))
    assert generated
    publish(root/"wiring.json", dict(stages=results, generated=generated, diagnostic_only=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    root = args.directory.resolve()
    os.environ.update(OMP_NUM_THREADS="1", TORCHDYNAMO_DISABLE="1", NANOCHAT_DTYPE="float32",
                      CUDA_VISIBLE_DEVICES="", WANDB_MODE="disabled", NANOCHAT_OFFLINE="1", HF_HUB_OFFLINE="1")
    torch.set_num_threads(1)
    if not args.resume:
        root.mkdir(parents=True, exist_ok=False)
        publish(root/"spec.json", fixture(root))
    run_pipeline(root/"spec.json")
    verify(root)


if __name__ == "__main__":
    main()
