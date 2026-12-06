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
if [[ "$#" -eq 0 ]]; then
    export CHAT_BACKEND="${CHAT_BACKEND:-ollama}"
    export AVATAR_ECHO_CANCEL="${AVATAR_ECHO_CANCEL:-1}"
fi

exec "$venv_dir/bin/python" live/app.py "$@"
