#!/usr/bin/env bash
launch_gpu() {
    local family=$1 root python
    shift
    root=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd) || return
    python=${NANOCHAT_TRAIN_PYTHON:-"$root/.venv/bin/python"}
    if [[ ! -x "$python" || -d "$python" ]]; then
        printf 'Set NANOCHAT_TRAIN_PYTHON to an executable Linux Python or create .venv.\n' >&2
        return 2
    fi
    # Keep the virtualenv symlink and resolve relative paths before changing directory.
    python=$(realpath -s -- "$python") || return
    cd -- "$root" || return
    exec "$python" -m scripts.run_training gpu "$family" "$@"
}

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
    launch_gpu consumer "$@"
fi
