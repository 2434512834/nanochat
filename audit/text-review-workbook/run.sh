#!/usr/bin/env bash
set -euo pipefail

audit_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(git -C "$audit_dir" rev-parse --show-toplevel)
baseline=d869b7be6f085e70ce38b1af0523a1a6adc77dbc
python=$(command -v "${PYTHON:-$repo/.venv/bin/python}") || {
    echo 'Set PYTHON to the Linux interpreter with the NanoChat test dependencies installed.' >&2
    exit 1
}
if [[ $python != /* ]]; then
    python=$PWD/$python
fi

if ! git -C "$repo" cat-file -e "$baseline^{commit}" 2>/dev/null; then
    git -C "$repo" fetch --no-tags origin "$baseline"
fi

workspace=$(mktemp -d)
trap 'rm -rf -- "$workspace"' EXIT
git -C "$repo" archive "$baseline" | tar -x -C "$workspace"
cp -a -- "$audit_dir/tests/." "$workspace/tests/"

cd -- "$workspace"
"$python" -m pytest -q \
    tests/data/test_text_review_workbook.py \
    tests/data/test_audit_rule_gap_samples.py \
    tests/data/test_corpus_language_audit.py \
    "$@"
