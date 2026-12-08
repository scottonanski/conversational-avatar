#!/usr/bin/env bash
set -e

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export KATE_LAUNCH_BACKEND=pmm

exec "$script_dir/launch-avatar.sh" "$@"
