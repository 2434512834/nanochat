#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 3 || ( $3 != mini && $3 != full ) ]]; then
    echo "Usage: bash runs/minimind_stages.sh RAW_DIR WORK_DIR {mini|full}" >&2
    exit 2
fi
raw=$(realpath "$1")
work=$(realpath -m "$2")
profile=$3
suffix=""
if [[ $profile == mini ]]; then
    suffix="_mini"
fi
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$repo"
export MINIMIND_PYTHON="${MINIMIND_PYTHON:-$repo/.venv/bin/python}"
export MINIMIND_TAG="${MINIMIND_TAG:-minimind-$profile-64m}"
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$work/checkpoints}"
export HF_HOME="${HF_HOME:-$work/huggingface}"
mkdir -p "$work"
exec > >(tee -a "$work/stages.log") 2>&1

echo "Verifying source files"
"$MINIMIND_PYTHON" - "$raw" <<'PY'
from pathlib import Path
import sys
from scripts.fetch_training_corpora import PINS, SIZES, verify

root = Path(sys.argv[1])
for name in ("pretrain_t2t_mini.jsonl", "sft_t2t_mini.jsonl",
             "pretrain_t2t.jsonl", "sft_t2t.jsonl", "rlaif.jsonl"):
    path = root / name
    if path.exists():
        verify(path, dict(size=SIZES[name], sha256=PINS[name], relative=name))
        print(f"VERIFIED {name} {SIZES[name]} {PINS[name]}", flush=True)
PY

echo "Preparing Base data and auditing the tokenizer"
if [[ ${MINIMIND_REUSE_PREP:-0} == 1 && -f "$work/base/coverage.json" ]]; then
    "$MINIMIND_PYTHON" - "$work/base/coverage.json" "pretrain_t2t$suffix.jsonl" <<'PY'
import json
from pathlib import Path
import sys
from scripts.fetch_training_corpora import PINS

report = json.loads(Path(sys.argv[1]).read_bytes())
if report["source"] != sys.argv[2] or report["source_sha256"] != PINS[sys.argv[2]]:
    raise ValueError("Prepared Base artifact is from a different corpus")
PY
else
    "$MINIMIND_PYTHON" -m scripts.prepare_minimind "$raw/pretrain_t2t$suffix.jsonl" --output "$work/base"
fi
tokenizer_args=(--dataset-path "$work/base" --max-chars 128000000)
if [[ -n ${MINIMIND_TOKENIZER_TRAIN_DATA:-} ]]; then
    tokenizer_args=(--dataset-path "$MINIMIND_TOKENIZER_TRAIN_DATA"
                    --max-chars "${MINIMIND_TOKENIZER_CHARS:-64000000}"
                    --quota-field domain --quotas-json "${MINIMIND_TOKENIZER_QUOTAS:?Missing tokenizer quotas}")
fi
"$MINIMIND_PYTHON" -m scripts.tok_train "${tokenizer_args[@]}" --vocab-size 6400 \
    --output-dir "$work/tokenizer" > "$work/tokenizer.log" 2>&1
revision=f92512d4cd6142fa9acc0d6022375049a8974bf6
official=${MINIMIND_OFFICIAL_DIR:-$repo/../official}
if [[ -f "$official/tokenizer.json" ]]; then
    cp "$official/tokenizer.json" "$work/minimind-tokenizer.json"
else
    curl --fail --silent --show-error --location --retry 3 \
        "${HF_ENDPOINT:-https://huggingface.co}/jingyaogong/minimind-3/resolve/$revision/tokenizer.json" \
        -o "$work/minimind-tokenizer.json"
fi
"$MINIMIND_PYTHON" -m scripts.minimind_tokenizer_audit --tokenizer-dir "$work/tokenizer" \
    --validation-data "$work/base" --official-tokenizer "$work/minimind-tokenizer.json" \
    --output "$work/tokenizer-audit.json"

echo "Training Base and preparing the SFT corpus"
"$MINIMIND_PYTHON" -m scripts.prepare_minimind "$raw/sft_t2t$suffix.jsonl" --output "$work/sft" \
    --tokenizer-dir "$work/tokenizer" --context 768 > "$work/sft-data.log" 2>&1 &
sft_prepare=$!
bash runs/minimind_64m.sh base "$work" --device-type=cuda --attention-backend=sdpa > "$work/base.log" 2>&1
wait "$sft_prepare"
"$MINIMIND_PYTHON" - "$work/sft/coverage.json" <<'PY'
import json
from pathlib import Path
import sys

report = json.loads(Path(sys.argv[1]).read_bytes())
rows = report["coverage"]["train"]
if not all(any(rows.get(kind, {}).get("rows", 0) for kind in kinds) for kinds in (
    ("single_turn", "multi_turn"), ("reasoning", "reasoning_tools"), ("tools", "reasoning_tools")
)):
    raise ValueError("SFT has no training coverage for at least one capability")
print("VERIFIED SFT coverage:", rows)
PY

echo "Training the two SFT passes"
bash runs/minimind_64m.sh sft "$work" --device-type=cuda --attention-backend=sdpa > "$work/sft.log" 2>&1
bash runs/minimind_64m.sh sft-second "$work" --device-type=cuda --attention-backend=sdpa > "$work/sft-second.log" 2>&1

echo "Running dialogue and benchmark comparisons"
read -r checkpoint step < <("$MINIMIND_PYTHON" - "$NANOCHAT_BASE_DIR" "$MINIMIND_TAG" <<'PY'
import json
from pathlib import Path
import sys
from nanochat.checkpoint_manager import CHECKPOINT_FAMILIES

checkpoint = Path(sys.argv[1]) / CHECKPOINT_FAMILIES["sft"] / f"{sys.argv[2]}-sft-2"
print(checkpoint, json.loads((checkpoint / "labels.json").read_bytes())["final"]["step"])
PY
)
baseline=()
if [[ -f "$official/model.safetensors" ]]; then
    baseline=(--baseline-dir "$official")
fi
"$MINIMIND_PYTHON" -m scripts.minimind_eval "$checkpoint" --step "$step" --output "$work/dialogue.json" "${baseline[@]}" \
    --dialogue configs/eval/minimind_dialogue.jsonl > "$work/dialogue.log" 2>&1
(
    eval_data=${MINIMIND_EVAL_DATA_DIR:-$repo/../benchmark-data}
    if [[ -f "$eval_data/READY" ]]; then
        cd "$eval_data"
        export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
        export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
    fi
    "$MINIMIND_PYTHON" -m scripts.minimind_eval "$checkpoint" --step "$step" --output "$work/benchmark.json" "${baseline[@]}"
) > "$work/benchmark.log" 2>&1
echo "Training and comparisons complete"
