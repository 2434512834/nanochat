#!/usr/bin/env bash
set -Eeuo pipefail

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd -- "$repo_dir"
exec "${NANOCHAT_PYTHON:-.venv/bin/python}" -m scripts.performance.benchmark_authenticated_base "$@"
