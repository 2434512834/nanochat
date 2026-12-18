#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

usage() {
    printf 'Usage: bash runs/acceptance.sh --cpu [pytest arguments] | --gpu | --quality\n' >&2
    exit 2
}

mode=${1:-}
[[ $mode == --cpu || $mode == --gpu || $mode == --quality ]] || usage
shift
if [[ $mode != --cpu && $# -ne 0 ]]; then usage; fi

report_root=${NANOCHAT_ACCEPT_REPORT_ROOT:-"$PWD/dev-ignore/acceptance"}
mkdir -p -- "$report_root"
report_root=$(realpath -e -- "$report_root")
report_dir=$(mktemp -d -- "$report_root/${mode#--}-XXXXXXXX")
log="$report_dir/output.log"
project_python="${NANOCHAT_4060_PYTHON:-${UV_PROJECT_ENVIRONMENT:-.venv}/bin/python}"
run_dir=
stage=preflight
reason='preflight failed; inspect output.log'
command_description=
started_at_utc=$(date -u '+%Y-%m-%dT%H:%M:%SZ')

write_result() {
    local code=$1
    local writer=$project_python
    [[ -x $writer ]] || writer=python3
    ACCEPT_MODE=$mode ACCEPT_CODE=$code ACCEPT_STAGE=$stage ACCEPT_REASON=$reason \
    ACCEPT_COMMAND=$command_description \
    ACCEPT_STARTED=$started_at_utc ACCEPT_REPORT_DIR=$report_dir ACCEPT_RUN_DIR=$run_dir \
    "$writer" - <<'PY'
import hashlib
import json
import os
from pathlib import Path
from datetime import datetime, timezone

root = Path(os.environ["ACCEPT_REPORT_DIR"])
run_text = os.environ["ACCEPT_RUN_DIR"]
run = Path(run_text) if run_text else None
code = int(os.environ["ACCEPT_CODE"])
mode = os.environ["ACCEPT_MODE"]
acceptance_path = run / "acceptance.json" if run else None
manifest_path = run / "run_manifest.json" if run else None
acceptance = None
manifest = None
for path, name in ((acceptance_path, "acceptance"), (manifest_path, "manifest")):
    if path is not None and path.is_file():
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            value = None
        if name == "acceptance":
            acceptance = value
        else:
            manifest = value
status = "passed" if code == 0 else "technical_failure"
if code and mode == "--cpu":
    status = "regression_failed"
if code and mode == "--quality" and isinstance(acceptance, dict) and acceptance.get("quality_passed") is False:
    status = "quality_failed"
source_sha = None
try:
    from nanochat.run_identity import source_fingerprint
    source_sha = source_fingerprint(Path.cwd())["sha256"]
except Exception:
    pass
lock = Path("uv.lock")
result = {
    "schema_version": 1,
    "mode": mode[2:], "status": status, "exit_code": code,
    "stage": os.environ["ACCEPT_STAGE"],
    "command": os.environ["ACCEPT_COMMAND"],
    "reason": "passed" if code == 0 else os.environ["ACCEPT_REASON"],
    "started_at_utc": os.environ["ACCEPT_STARTED"],
    "finished_at_utc": datetime.now(timezone.utc).isoformat(),
    "log": str(root / "output.log"),
    "run_dir": str(run) if run else None,
    "run_manifest": str(manifest_path) if manifest_path and manifest_path.is_file() else None,
    "acceptance": str(acceptance_path) if acceptance_path and acceptance_path.is_file() else None,
    "source_sha256": (manifest.get("source_sha256") if isinstance(manifest, dict) else source_sha),
    "acceptance_script_sha256": hashlib.sha256(Path("runs/acceptance.sh").read_bytes()).hexdigest(),
    "dependency_lock_sha256": hashlib.sha256(lock.read_bytes()).hexdigest() if lock.is_file() else None,
    "dataset_sha256": manifest.get("dataset_sha256") if isinstance(manifest, dict) else None,
    "settings_sha256": manifest.get("settings_sha256") if isinstance(manifest, dict) else None,
    "tokenizer_sha256": manifest.get("tokenizer_sha256") if isinstance(manifest, dict) else None,
    "quality_policy_sha256": manifest.get("quality_policy_sha256") if isinstance(manifest, dict) else None,
    "suite_sha256": (manifest.get("quality_policy") or {}).get("suite_sha256") if isinstance(manifest, dict) else None,
    "quality_passed": acceptance.get("quality_passed") if isinstance(acceptance, dict) else None,
    "device": "cpu" if mode == "--cpu" else "cuda",
}
target = root / "result.json"
staged = root / "result.json.tmp"
staged.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
os.replace(staged, target)
PY
}

on_exit() {
    local code=$?
    trap - EXIT
    set +e
    write_result "$code"
    local write_code=$?
    if (( write_code != 0 )); then
        printf 'Could not write acceptance result.json (exit %s).\n' "$write_code" >&2
        code=1
    fi
    printf 'Acceptance %s (exit %s): %s/result.json\n' "${mode#--}" "$code" "$report_dir"
    exit "$code"
}
trap on_exit EXIT
exec > >(tee -a "$log") 2>&1
printf 'Acceptance %s report: %s\n' "${mode#--}" "$report_dir"

case "$mode" in
    --cpu)
        stage=cpu_regression
        reason='CPU pytest regression failed; inspect output.log'
        [[ -x $project_python ]] || {
            printf 'Project Python is not executable: %s\n' "$project_python" >&2
            exit 2
        }
        targets=(tests data/tests data/data_auditor/tests)
        if (( $# )); then targets=("$@"); fi
        command_description="pytest -q ${targets[*]}"
        CUDA_VISIBLE_DEVICES='' PYTHONPATH="$PWD/data:$PWD${PYTHONPATH:+:$PYTHONPATH}" \
            "$project_python" -m pytest -q "${targets[@]}"
        ;;
    --gpu)
        stage=gpu_smoke
        reason='4060 GPU smoke failed; inspect output.log and run.log'
        run_dir=$(realpath -m -- "${NANOCHAT_ACCEPT_RUN_DIR:-$report_dir/run}")
        command_description='BASE_STEPS=3 SFT_STEPS=2 bash runs/4060.sh'
        env -u NANOCHAT_4060_QUALITY_POLICY -u NANOCHAT_4060_EVAL_SUITE \
            -u NANOCHAT_4060_SPLIT_AUDIT_REPORT \
            BASE_STEPS=3 SFT_STEPS=2 NANOCHAT_4060_RUN_DIR="$run_dir" bash runs/4060.sh
        ;;
    --quality)
        stage=sealed_quality_preflight
        reason='sealed quality inputs are missing or invalid'
        [[ -n ${NANOCHAT_ACCEPT_SEALED_SUITE:-} && -n ${NANOCHAT_ACCEPT_QUALITY_POLICY:-} && \
           -n ${NANOCHAT_ACCEPT_SPLIT_AUDIT_REPORT:-} ]] || {
            printf 'Formal quality requires NANOCHAT_ACCEPT_SEALED_SUITE, NANOCHAT_ACCEPT_QUALITY_POLICY and NANOCHAT_ACCEPT_SPLIT_AUDIT_REPORT.\n' >&2
            exit 2
        }
        suite=$(realpath -e -- "$NANOCHAT_ACCEPT_SEALED_SUITE")
        policy=$(realpath -e -- "$NANOCHAT_ACCEPT_QUALITY_POLICY")
        audit=$(realpath -e -- "$NANOCHAT_ACCEPT_SPLIT_AUDIT_REPORT")
        if cmp -s -- "$suite" eval/zh_capability_dev_v1.jsonl; then
            printf 'The 15-question development suite cannot be used as a sealed quality suite.\n' >&2
            exit 2
        fi
        run_dir=$(realpath -m -- "${NANOCHAT_ACCEPT_RUN_DIR:-$report_dir/run}")
        export NANOCHAT_4060_RUN_DIR="$run_dir"
        export NANOCHAT_4060_EVAL_SUITE="$suite"
        export NANOCHAT_4060_QUALITY_POLICY="$policy"
        export NANOCHAT_4060_PROFILE=formal
        export NANOCHAT_4060_SPLIT_AUDIT_REPORT="$audit"
        command_description='bash runs/4060.sh with sealed suite and quality policy'
        stage=sealed_quality_workflow
        reason='sealed quality workflow failed; inspect output.log, run.log and acceptance.json'
        bash runs/4060.sh
        ;;
esac

if [[ $mode != --cpu ]]; then
    stage=acceptance_check
    reason='campaign acceptance is missing or did not pass'
    "$project_python" - "$run_dir" "$mode" <<'PY'
import json
from pathlib import Path
import sys

report = Path(sys.argv[1]) / "acceptance.json"
try:
    value = json.loads(report.read_text(encoding="utf-8"))
except (OSError, ValueError) as error:
    raise SystemExit(f"Cannot read campaign acceptance: {error}")
if value.get("resumable") is not True or value.get("inferable") is not True:
    raise SystemExit("Campaign acceptance did not verify resume and inference")
formal = sys.argv[2] == "--quality"
if formal and value.get("quality_passed") is not True:
    raise SystemExit(3)
if not formal and value.get("quality_passed") is not None:
    raise SystemExit("GPU smoke unexpectedly used a formal quality policy")
PY
fi
stage=completed
reason=passed
