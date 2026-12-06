#!/usr/bin/env bash
# PrelimutensAIWorks — Linux Model Pre-Installer
# Usage:
#   ./preinstall.sh            (downloads CPU ONNX models + asks about Qwen 27B GGUF & mmproj)
#   ./preinstall.sh --all      (downloads EVERYTHING including Qwen3.8-27B-UD-IQ4_XS + mmproj)
#   ./preinstall.sh --cpu-only (downloads ONLY FastEmbed Embedding, Reranker & RapidOCR)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if ! command -v uv >/dev/null 2>&1; then
    echo "[Preinstall] Installing uv package manager..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
fi

echo "[Preinstall] Syncing Python dependencies..."
uv sync

uv run python scripts/preinstall_models.py "$@"
