#!/usr/bin/env bash
set -Eeuo pipefail

export NANOCHAT_LAUNCH_PROFILE=runcpu
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/speedrun.sh" "$@"
