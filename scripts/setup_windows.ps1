$ErrorActionPreference = "Stop"

Set-Location (Split-Path $PSScriptRoot -Parent)

if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) {
    throw "NVIDIA driver not found. Install a current NVIDIA driver and reboot."
}

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    if (-not (Get-Command winget -ErrorAction SilentlyContinue)) {
        throw "Install uv from https://docs.astral.sh/uv/ and rerun this script."
    }
    winget install --id astral-sh.uv -e --accept-package-agreements --accept-source-agreements
    $userPath = [Environment]::GetEnvironmentVariable("Path", "User")
    $machinePath = [Environment]::GetEnvironmentVariable("Path", "Machine")
    $env:Path = "$userPath;$machinePath"
}

uv python install 3.13
uv sync --frozen --extra dev
uv run python -c "import torch; assert torch.cuda.is_available(), 'CUDA is not available'; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))"
uv run python scripts/smoke_test.py

Write-Host ""
Write-Host "Environment ready. Run the full reproduction with:"
Write-Host "uv run python scripts/reproduce_public.py --download-data"
