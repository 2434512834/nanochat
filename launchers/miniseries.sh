#!/usr/bin/env bash
set -Eeuo pipefail

export NANOCHAT_LAUNCH_PROFILE=miniseries
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/speedrun.sh" "$@"
