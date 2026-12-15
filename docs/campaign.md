# Base → SFT campaign on a 4060

Run the workflow from Linux or WSL. It converts the LCCC source into Parquet, trains a
tokenizer, trains Base, evaluates Base on the test split, fine-tunes SFT,
evaluates SFT on the fixed Chinese development suite, and verifies that the
published checkpoints can resume and infer.

On the GPU server, `runs/4060.yaml` points to the extracted LCCC-Base source at
`/hy-tmp/datasets/LCCC-Base/source`. The tokenizer, BASE, and SFT all read the
same converted dataset at `/hy-tmp/datasets/LCCC-Base/parquet/lccc_base`.
The preset trains a 13,000-token vocabulary and uses ReLU² with four query
heads and two KV heads. Set `model.ffn_activation` to `swiglu` for a fresh
comparison run. The attention preflight selects the backend on the installed GPU.
To use an existing CUDA Python environment, set
`NANOCHAT_4060_PYTHON` to its interpreter.

On WSL, the source and output directories can still be overridden.

```bash
cd /mnt/d/Python/nanochat
LCCC_SOURCE_DIR=/mnt/d/LLM数据集/LCCC-base-split \
PARQUET_OUTPUT_DIR=/mnt/d/Python/nanochat/dev-ignore/4060-data-20261213 \
bash runs/4060.sh
```

The LCCC preset now uses `duplicate_policy: drop`, retaining validation, then
test, then training examples when normalized text repeats. The full local source
had three validation/test overlaps; the converted version above has none left.
Use a new output directory for another source or conversion policy. An optional
`NANOCHAT_4060_CONVERT_CONFIG` selects a separate YAML policy and freezes its
SHA256 in the run settings.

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
Set `NANOCHAT_GPU_BUDGET_HOURS` to enforce a shared cap across Base, its required
evaluations, SFT, and the fixed SFT evaluation; the
optional `NANOCHAT_BUDGET_RESERVE_SECONDS` and
`NANOCHAT_BUDGET_EXPECTED_STEP_SECONDS` set the conservative save/evaluation
reserve and first Base update estimate. The cap and estimates are frozen in
the run settings. Each process attempt is charged even when it fails before a
checkpoint. The wrapper records the GPU child process to block concurrent
restart while an orphan remains. Post-acceptance `PUBLIC_EVAL` and `chat_cli`
are outside this cap. A forced kill between child launch and its PID record is
the remaining small accounting window; after a reboot, unfinished attempts are
conservatively estimated from UTC time.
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
`NANOCHAT_4060_QUALITY_POLICY` to the policy file. Also set
`NANOCHAT_4060_SPLIT_AUDIT_REPORT` to a passing audit for the converted
training dataset. The campaign freezes the
policy digest at initialization, rejects a different suite or protocol, and
reports `quality_passed: true` or `false` against the declared threshold and
verified split isolation and exact-overlap checks. Formal scoring requires all
scored cases to be declared `unseen`, and a complete near-duplicate audit with
a character 5-gram Jaccard threshold no higher than 0.85. The current LCCC
data has no complete source-group IDs or human near-duplicate review, so its
split audit remains `needs_review` and cannot pass this formal gate.
`protocol_sha256` is the fixed evaluation protocol hash for the intended
renderer, scorer, tokenizer, generation settings, context and compute policy;
it must be determined before evaluating the candidate. The development suite
remains diagnostic when no policy is provided.

For a dataset with source-group IDs, `python -m data.cli near-duplicates
--dataset-dir /path/to/dataset --full-scan` generates the complete cross-split
5-gram candidate review within explicit resource limits. Review any candidates
in a separate decision file, then pass that file to `data.cli split-audit`.
An index/comparison limit or truncated candidate list keeps the audit from
passing. Previously published candidate files are never overwritten; archive
and inspect them before rerunning after an interrupted scan.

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

The plan also protects the first campaign SFT checkpoint because its metadata
identifies the Base source.

The CPU process test exercises Base termination and resume, SFT crash and
resume, both evaluations, acceptance, and the synthetic task SFT adapter:

```bash
NANOCHAT_RUN_CAMPAIGN_SMOKE=1 .venv/bin/python -m pytest -q tests/test_campaign_process.py
```

The smaller state-machine tests run with `.venv/bin/python -m pytest -q
tests/test_campaign.py`. The CPU smoke does not establish GPU speed or a quality
threshold; use the real 4060 workflow for those observations.

## Local acceptance entry

`runs/acceptance.sh` writes `output.log` and `result.json` in a fresh directory
under `dev-ignore/acceptance` (override with `NANOCHAT_ACCEPT_REPORT_ROOT`). It
returns the underlying failure code, so a CI job or release command can use it
as a gate. The report records the source and script digests, dependency lock,
device, run directory, available campaign identities, status, and exit reason.

```bash
# CPU only; omit the test path for the complete tests/ and data/tests/ suites.
bash runs/acceptance.sh --cpu tests/test_campaign.py

# Real 4060 Ti diagnostic smoke: Base 3 updates, SFT 2 updates, then acceptance.
bash runs/acceptance.sh --gpu

# Formal candidate run; supply a separately reviewed, sealed suite and policy.
NANOCHAT_ACCEPT_SEALED_SUITE=/path/to/sealed.jsonl \
NANOCHAT_ACCEPT_QUALITY_POLICY=/path/to/policy.json \
NANOCHAT_ACCEPT_SPLIT_AUDIT_REPORT=/path/to/split_audit.json \
NANOCHAT_ACCEPT_RUN_DIR=/path/to/candidate/run \
bash runs/acceptance.sh --quality
```

The quality entry refuses the repository's 15-question development suite,
requires a predeclared policy, and passes only if campaign acceptance reports
`quality_passed: true`. The GPU smoke forces diagnostic mode and cannot produce
a formal quality pass. For an existing candidate, set `BASE_STEPS` and
`SFT_STEPS` to its frozen workflow values; a mismatch is rejected. A fresh run
uses the workflow defaults when these variables are absent. A code failure,
OOM, empty evaluation, or invalid artifact exits nonzero
and leaves its log and result record. This repository has no CI configuration;
the deployment owner must wire the desired entries into the actual CI/release
job before claiming automatic enforcement.
