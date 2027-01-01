#!/usr/bin/env bash
source "$(dirname -- "${BASH_SOURCE[0]}")/consumer.sh" || exit
launch_gpu a800 "$@"
