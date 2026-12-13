# Base → SFT campaign on a 4060

Run the workflow from WSL. It converts the LCCC source into Parquet, trains a
tokenizer, trains Base, evaluates Base on the test split, fine-tunes SFT,
evaluates SFT on the fixed Chinese development suite, and verifies that the
published checkpoints can resume and infer.

```bash
cd /mnt/d/Python/nanochat
LCCC_SOURCE_DIR=/mnt/d/LLM数据集/LCCC-base-split \
PARQUET_OUTPUT_DIR=/mnt/d/data/nanochat \
bash runs/4060.sh
```

Each invocation without `NANOCHAT_4060_RUN_DIR` creates a unique run directory
under `dev-ignore/4060`. The directory appears in the console output and holds
`run.log`, checkpoints, reports, `run_manifest.json`, and `acceptance.json`.
Set `NANOCHAT_4060_ROOT` to move the parent directory. To continue an interrupted
run, pass its exact directory:

```bash
NANOCHAT_4060_RUN_DIR=/path/to/existing/run \
NANOCHAT_4060_MODE=resume bash runs/4060.sh
```

`NANOCHAT_4060_MODE=fresh` requires an unused run directory. The default `auto`
creates a new manifest or resumes the exact manifest in the selected directory.
The manifest freezes the model tag, Base/SFT update targets, settings, converted
data digest, tokenizer digest, and run ID. A resume with changed inputs fails
before training. `NANOCHAT_DATASET_SHA256` in each checkpoint is the digest of
the converted Parquet manifest bytes and every train/val/test shard byte; it
must match the campaign manifest. The run ID and tokenizer digest must match as
well. The manifest also freezes the allowlisted source snapshot and dependency
lock digest, so a changed training implementation requires a new run. An intact
older checkpoint is used when a newer save is damaged, with the
rejected step recorded in the manifest. Ambiguous runs are never selected
silently; inspect candidates with `python -m scripts.campaign
choose-resumable --root /path/to/runs` or supply `--run-id`.

The workflow records a report only when its checkpoint identity, protocol, and
sample coverage validate. `acceptance.json` records whether both checkpoints
restore with optimizer and exact resume state, and whether the SFT checkpoint
loads and produces finite logits on a CPU forward pass. It reports
`quality_passed: null`: the fixed suite is a development diagnostic, and no
sealed test suite with a declared passing threshold is provided here.

For a sealed evaluation, prepare a separate suite and freeze a quality policy
before starting the campaign:

```json
{
  "version": 1,
  "suite_sha256": "<64 lowercase hex digits>",
  "protocol_sha256": "<64 lowercase hex digits>",
  "min_items": 100,
  "min_accuracy": 0.6
}
```

Set `NANOCHAT_4060_EVAL_SUITE` to that suite and
`NANOCHAT_4060_QUALITY_POLICY` to the policy file. The campaign freezes the
policy digest at initialization, rejects a different suite or protocol, and
reports `quality_passed: true` or `false` against the declared threshold.
`protocol_sha256` is the fixed evaluation protocol hash for the intended
renderer, scorer, tokenizer, generation settings, context and compute policy;
it must be determined before evaluating the candidate. The development suite
remains diagnostic when no policy is provided.

To inspect checkpoint retention and space for more versions, run:

```bash
.venv/bin/python -m scripts.checkpoint_retention \
  --run-root /path/to/existing/run \
  --checkpoint-dir /path/to/existing/run/base_checkpoints/lccc-d2-fa2 \
  --keep-recent 2 --future-versions 5
```

The JSON identifies steps protected by `latest/best/final`, downstream
checkpoint/report references, and the recent-step reserve. It estimates future
write space on the checkpoint filesystem. This command is a dry run and does
not remove any artifact.

The CPU process test exercises Base termination and resume, SFT crash and
resume, both evaluations, acceptance, and the synthetic task SFT adapter:

```bash
NANOCHAT_RUN_CAMPAIGN_SMOKE=1 .venv/bin/python -m pytest -q tests/test_campaign_process.py
```

The smaller state-machine tests run with `.venv/bin/python -m pytest -q
tests/test_campaign.py`. The CPU smoke does not establish GPU speed or a quality
threshold; use the real 4060 workflow for those observations.
