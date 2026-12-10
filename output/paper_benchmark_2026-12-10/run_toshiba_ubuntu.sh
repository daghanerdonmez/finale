#!/usr/bin/env bash
set -euo pipefail
task_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

if command -v python3.13 >/dev/null 2>&1; then
    task_python="$(command -v python3.13)"
else
    if command -v uv >/dev/null 2>&1; then
        task_uv="$(command -v uv)"
    elif [[ -x "$task_dir/.tools/uv" ]]; then
        task_uv="$task_dir/.tools/uv"
    else
        echo "Installing uv locally (no sudo, no shell profile changes)..."
        mkdir -p "$task_dir/.tools"
        task_installer="$(mktemp)"
        trap 'rm -f "$task_installer"' EXIT
        if command -v curl >/dev/null 2>&1; then
            curl --proto '=https' --tlsv1.2 -LsSf https://astral.sh/uv/0.13.13/install.sh -o "$task_installer"
        elif command -v wget >/dev/null 2>&1; then
            wget -q https://astral.sh/uv/0.13.13/install.sh -O "$task_installer"
        else
            echo "Install curl or wget, then rerun this command." >&2
            exit 1
        fi
        UV_INSTALL_DIR="$task_dir/.tools" UV_NO_MODIFY_PATH=1 sh "$task_installer"
        rm -f "$task_installer"
        trap - EXIT
        task_uv="$task_dir/.tools/uv"
    fi
    "$task_uv" python install 3.13
    task_python="$("$task_uv" python find 3.13)"
fi

"$task_python" "$task_dir/setup.py"
if [[ "${1:-}" == "--setup-only" ]]; then
    exit 0
fi
exec "$task_dir/.venv/bin/python" -u "$task_dir/benchmark.py" toshiba "$@"
