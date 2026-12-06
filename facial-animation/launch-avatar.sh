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
exec "$venv_dir/bin/python" live/app.py "$@"
