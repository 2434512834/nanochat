#!/usr/bin/env bash
# Isolated WSL experiments. Calling this file without arguments only prints help.
set -euo pipefail
visible=${CUDA_VISIBLE_DEVICES-0}
export CUDA_VISIBLE_DEVICES="${visible%%,*}"
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
python="${NANOCHAT_TRAIN_PYTHON:-python}"
case "${1:-}" in
  train|search)
    cmd=$1
    shift
    [[ $cmd = train ]] && cmd=experiment
    exec "$python" -m "advanced_llm.$cmd" "$@"
    ;;
  curriculum)
    if [[ $# -ne 4 || ( $2 != cuda && $2 != cpu ) ]]; then
      echo 'Usage: curriculum cuda|cpu DATASET NEW_DIRECTORY' >&2
      exit 2
    fi
    root=$4
    mkdir -- "$root"
    common=(--device "$2" --dataset "$3")
    "$python" -m advanced_llm.experiment configs/advanced_llm/A9_base.json "${common[@]}" --out "$root/base"
    steps=$("$python" -c 'from advanced_llm.config import load;print(load("configs/advanced_llm/A9_base.json").training.steps)')
    printf -v last 'step-%06d.json' "$steps"
    exec "$python" -m advanced_llm.experiment configs/advanced_llm/A9_extended.json "${common[@]}" \
      --sft-from "$root/base/A9_base/$last" --out "$root/sft"
    ;;
  ""|--help|-h)
    echo 'Use train --help, search --help or curriculum cuda|cpu DATASET NEW_DIRECTORY.'
    ;;
  *) echo 'Unknown advanced experiment' >&2; exit 2;;
esac
