#!/usr/bin/env bash
set -e

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
app_dir="$script_dir/../float-eval"
venv_dir="$app_dir/ff"

if [[ ! -r "$venv_dir/bin/activate" || ! -x "$venv_dir/bin/python" ]]; then
    printf 'Avatar Python environment is missing or incomplete at %s\n' "$venv_dir" >&2
    exit 1
fi

cd -- "$app_dir"
source "$venv_dir/bin/activate"
# Return large freed host buffers to the OS (measured: avatar RSS 2.2-2.4 GB instead of 5.7-6.1 GB
# over 5-minute full-app runs, same first-paint latency; efficiency-research/runs/F5, F6).
export MALLOC_MMAP_THRESHOLD_="${MALLOC_MMAP_THRESHOLD_:-262144}"
if [[ "$#" -eq 0 ]]; then
    export CHAT_BACKEND="${CHAT_BACKEND:-ollama}"
    export AVATAR_ECHO_CANCEL="${AVATAR_ECHO_CANCEL:-1}"
fi

exec "$venv_dir/bin/python" live/app.py "$@"
