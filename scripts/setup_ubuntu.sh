#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "NVIDIA driver not found. Install a current Ubuntu NVIDIA driver and reboot." >&2
    exit 1
fi

if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi

if ! command -v bsdtar >/dev/null 2>&1; then
    sudo apt-get update
    sudo apt-get install -y libarchive-tools
fi

uv python install 3.13
uv sync --frozen --extra dev
uv run python -c "import torch; assert torch.cuda.is_available(), 'CUDA is not available'; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))"
uv run python scripts/smoke_test.py

echo
echo "Environment ready. Run the full reproduction with:"
echo "uv run python scripts/reproduce_public.py --download-data"
