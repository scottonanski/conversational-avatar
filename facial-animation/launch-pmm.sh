#!/usr/bin/env bash
set -e

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export CHAT_BACKEND=pmm
export PMM_MODEL="${PMM_MODEL:-ollama:granite4.2:8b}"

exec "$script_dir/launch-avatar.sh" "$@"
