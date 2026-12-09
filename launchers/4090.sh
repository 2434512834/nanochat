#!/usr/bin/env bash
set -Eeuo pipefail

export NANOCHAT_LAUNCH_PROFILE=4090
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/speedrun.sh" "$@"
