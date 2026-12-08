#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

fail() { printf 'Kate setup: %s\n' "$*" >&2; exit 1; }
doctor_args=(--interactive)
for arg in "$@"; do
    case "$arg" in
        --pmm) export KATE_LAUNCH_BACKEND=pmm ;;
        --pull-models) doctor_args+=(--pull-models) ;;
        -h|--help) printf 'Usage: ./setup.sh [--pmm] [--pull-models]\n'; exit 0 ;;
        *) fail "unknown option $arg (see ./setup.sh --help)" ;;
    esac
done

source /etc/os-release
[[ "$ID" == ubuntu && ( "$VERSION_ID" == 24.04 || "$VERSION_ID" == 26.04 ) && "$(uname -m)" == x86_64 ]] ||
    fail "the supported targets are Ubuntu 24.04 and 26.04 LTS on x86-64"
grep -qiw avx2 /proc/cpuinfo || fail "the portable speech runtime requires an AVX2-capable CPU"
for command in git curl uv ffmpeg pactl nvidia-smi flock; do
    command -v "$command" >/dev/null || fail "missing $command. See README.md for prerequisites"
done
printf 'Detected NVIDIA hardware (name, driver, VRAM):\n'
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader ||
    fail 'the NVIDIA driver must be working before setup'
exec 9>"${PWD}/.kate-setup.lock"
flock 9
if [[ ! -x .venv/bin/python || ! -f models/float/float.pth ]]; then
    available="$(df -Pk . | awk 'NR==2 {print $4}')"
    (( available >= 20 * 1024 * 1024 )) || fail "allow at least 20 GiB free for the first installation"
fi

git submodule update --init -- third_party/fast-float
uv python install "$(cat .python-version)"
UV_PROJECT_ENVIRONMENT="$PWD/.venv" uv sync --locked
.venv/bin/python -m scripts.install_assets
.venv/bin/python -m scripts.install_whistle_engine
.venv/bin/python -m scripts.doctor "${doctor_args[@]}"
