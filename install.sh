#!/usr/bin/env bash
# PrelimutensAIWorks — Linux Installer
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "=== PrelimutensAIWorks — Linux Installer ==="

# 1. Ensure Astral uv is installed
if ! command -v uv >/dev/null 2>&1; then
    echo "[1/3] Installing uv package manager..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
else
    echo "[1/3] uv detected: $(uv --version)"
fi

# 2. Sync Python + C++/Rust dependencies
echo "[2/3] Syncing virtual environment and dependencies..."
uv sync

# 3. Run cross-platform interactive setup wizard (forwards any CLI flags!)
echo "[3/3] Launching Setup Wizard..."
uv run python scripts/setup_wizard.py "$@"
