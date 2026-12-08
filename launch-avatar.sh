#!/usr/bin/env bash
set -e

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
venv_dir="$script_dir/.venv"

if [[ "${1:-}" == "--ollama-cloud" ]]; then
    if [[ -z "${2:-}" || "$2" == -* ]]; then
        printf 'Usage: %s --ollama-cloud MODEL\n' "$0" >&2
        exit 2
    fi
    export KATE_LAUNCH_BACKEND=ollama
    export AVATAR_OLLAMA_CLOUD_MODEL="$2"
    shift 2
fi

if [[ ! -r "$venv_dir/bin/activate" || ! -x "$venv_dir/bin/python" ]]; then
    printf 'Kate needs a Python environment at %s. Run ./setup.sh from %s.\n' "$venv_dir" "$script_dir" >&2
    exit 1
fi

cd -- "$script_dir"
source "$venv_dir/bin/activate"
# Return large freed host buffers to the OS (measured: avatar RSS 2.2-2.4 GB instead of 5.7-6.1 GB
# over 5-minute full-app runs, same first-paint latency).
export MALLOC_MMAP_THRESHOLD_="${MALLOC_MMAP_THRESHOLD_:-262144}"

exec "$venv_dir/bin/python" -m app.main "$@"
