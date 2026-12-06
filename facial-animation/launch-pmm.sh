#!/usr/bin/env bash
set -e

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export CHAT_BACKEND=pmm
export PMM_MODEL="${PMM_MODEL:-ollama:qwen2.5:1.5b}"

exec "$script_dir/launch-avatar.sh" "$@"
